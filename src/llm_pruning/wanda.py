"""Reversible sequential-block Wanda for ordinary HF Llama/Qwen2 linear weights.

Supported stacks (``decoder_stack``): causal LMs with ``model.layers``; the language
decoder of Qwen2-VL/Qwen2.5-VL (``part="language"``); and the Qwen2-VL vision tower
blocks (``part="vision"``: qkv/proj/fc1/fc2 on packed patch tokens, no padding). The
patch merger is never pruned. For vision-language models, calibration batches carry the
processor's image inputs as well; one part is pruned per context.

Rank |weight| * input L2 norm within each output row, prune floor(sparsity *
input_width) entries, then propagate calibration through the pruned block.
Padding is excluded. No component rankings, recovery training or sparse kernels.

Optional protection keeps whole weight rows/columns (``ProtectedLines``) and
matches plain Wanda's zero count per matrix: each row first loses its row budget
from unprotected entries; any shortfall is removed from the lowest remaining
Wanda scores of the same matrix. Layer-wise and model-wise budgets are unchanged.

``SequentialPruning`` is the shared calibration/propagation/restoration loop; other
calibrated pruners (``sparsegpt.SparseGPTPruning``) subclass it. A per-block sparsity
list (``band_sparsities``) reallocates the budget across layers at a fixed model total.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math

import torch

from .components import ComponentRegistry


def _check_sparsity(sparsity):
    if isinstance(sparsity, bool) or not isinstance(sparsity, (int, float)) or not math.isfinite(sparsity) or not 0 <= sparsity <= 1:
        raise ValueError("sparsity must be finite and in [0, 1]")


def _row_budget(weight, input_norm, sparsity):
    _check_sparsity(sparsity)
    if weight.ndim != 2 or input_norm.shape != (weight.shape[1],):
        raise ValueError("Expected a matrix and one norm per input channel")
    if not torch.isfinite(weight).all() or not torch.isfinite(input_norm).all() or (input_norm < 0).any():
        raise ValueError("Wanda weights/norms must be finite; norms nonnegative")
    return math.floor(weight.shape[1] * sparsity + 1e-10)


def _metric(weight, input_norm):
    metric = weight.detach().float().abs() * input_norm.to(weight.device).float()
    if not torch.isfinite(metric).all():
        raise ValueError("Non-finite Wanda importance")
    return metric


def wanda_indices(weight, input_norm, sparsity):
    """Stable row-wise ranking; ties remove lower input indices first."""
    count = _row_budget(weight, input_norm, sparsity)
    return torch.argsort(_metric(weight, input_norm), dim=1, stable=True)[:, :count]


@dataclass(frozen=True)
class ProtectedLines:
    """Whole output rows and input columns of one weight matrix that Wanda keeps."""

    rows: tuple[int, ...] = ()
    columns: tuple[int, ...] = ()

    def __post_init__(self):
        for field in ("rows", "columns"):
            values = getattr(self, field)
            if isinstance(values, (str, bytes)) or any(type(value) is not int or value < 0 for value in values):
                raise ValueError(f"Protected {field} must be nonnegative integers")
            object.__setattr__(self, field, tuple(sorted(set(values))))

    def check(self, shape):
        rows, columns = shape
        if (self.rows and self.rows[-1] >= rows) or (self.columns and self.columns[-1] >= columns):
            raise ValueError(f"Protected lines exceed weight shape {tuple(shape)}")

    def count(self, shape):
        """Number of distinct protected weight entries in a matrix of ``shape``."""
        self.check(shape)
        rows, columns = shape
        return len(self.rows) * columns + len(self.columns) * rows - len(self.rows) * len(self.columns)

    def mask(self, shape, device=None):
        self.check(shape)
        row_mask = torch.zeros(shape[0], dtype=torch.bool, device=device)
        column_mask = torch.zeros(shape[1], dtype=torch.bool, device=device)
        row_mask[torch.tensor(self.rows, dtype=torch.long, device=device)] = True
        column_mask[torch.tensor(self.columns, dtype=torch.long, device=device)] = True
        return row_mask, column_mask

    def to_dict(self):
        return {"rows": list(self.rows), "columns": list(self.columns)}


def _check_protected_budget(shape, protected, row_budget, name="weight"):
    rows, columns = shape
    if rows * columns - protected.count(shape) < rows * row_budget:
        raise ValueError(f"Protection leaves too few unprotected weights to match the Wanda budget in {name}")


def protected_wanda_selection(weight, input_norm, sparsity, protected, *, chunk_rows=128):
    """Boolean zero selection with plain Wanda's per-matrix count, sparing ``protected``.

    Returns ``(selected, reallocated)``. With no protected lines this equals the
    row-wise ``wanda_indices`` selection. Reallocated entries use the same metric
    across the matrix; ties remove lower flat (row-major) indices first.
    """
    if not isinstance(protected, ProtectedLines):
        raise ValueError("protected must be ProtectedLines")
    if type(chunk_rows) is not int or chunk_rows <= 0:
        raise ValueError("chunk_rows must be a positive integer")
    count = _row_budget(weight, input_norm, sparsity)
    _check_protected_budget(weight.shape, protected, count)
    rows, _columns = weight.shape
    row_mask, column_mask = protected.mask(weight.shape, weight.device)
    selected = torch.zeros(weight.shape, dtype=torch.bool, device=weight.device)
    for start in range(0, rows, chunk_rows):
        block = slice(start, start + chunk_rows)
        spared = row_mask[block, None] | column_mask[None, :]
        metric = _metric(weight[block], input_norm).masked_fill(spared, math.inf)
        order = torch.argsort(metric, dim=1, stable=True)[:, :count]
        selected[block].scatter_(1, order, ~spared.gather(1, order))
    reallocated = rows * count - int(selected.sum())
    if reallocated:
        spared = selected | row_mask[:, None] | column_mask[None, :]
        metric = _metric(weight, input_norm).masked_fill(spared, math.inf).flatten()
        selected.view(-1)[torch.argsort(metric, stable=True)[:reallocated]] = True
    return selected, reallocated


BASE_INPUTS = frozenset({"input_ids", "attention_mask"})
VISION_LANGUAGE_TYPES = frozenset({"qwen2_vl", "qwen2_5_vl"})


DECODER_PROJECTIONS = tuple(f"self_attn.{p}_proj" for p in "qkvo") + tuple(f"mlp.{p}_proj" for p in ("gate", "up", "down"))
VISION_PROJECTIONS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
PARTS = ("language", "vision")


@dataclass(frozen=True)
class DecoderStack:
    """Where a prunable block stack lives, its config, name prefix, calibration inputs and projections.

    ``packed`` stacks take [tokens, width] hidden states with no padding (all tokens count).
    """

    layers: torch.nn.ModuleList
    config: object
    prefix: str
    inputs: frozenset
    projections: tuple = DECODER_PROJECTIONS
    packed: bool = False


def decoder_stack(model, part="language"):
    """Explicit adapters only; anything else is refused."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}")
    model_type = model.config.model_type
    if model_type in VISION_LANGUAGE_TYPES:
        inputs = BASE_INPUTS | {"position_ids", "pixel_values", "image_grid_thw", "mm_token_type_ids"}
        if part == "vision":
            if model_type != "qwen2_vl":
                raise ValueError("Vision-tower adapter covers Qwen2-VL only (Qwen2.5-VL uses windowed blocks)")
            vision = model.config.vision_config
            layers = model.model.visual.blocks
            if len(layers) != vision.depth:
                raise ValueError("Unexpected vision tower layout")
            return DecoderStack(layers, vision, "model.visual.blocks", inputs, VISION_PROJECTIONS, packed=True)
        text = model.config.text_config
        layers = model.model.language_model.layers
        if len(layers) != text.num_hidden_layers:
            raise ValueError("Unexpected vision-language decoder layout")
        return DecoderStack(layers, text, "model.language_model.layers", inputs)
    if part != "language":
        raise ValueError("Only vision-language models have a vision part")
    ComponentRegistry(model)  # Validate supported standard decoder layout.
    return DecoderStack(model.model.layers, model.config, "model.layers", BASE_INPUTS | {"position_ids"})


def projection_layers(model, part="language"):
    """Explicit architecture adapter: the stack's named linear projections only."""
    stack = decoder_stack(model, part)
    if getattr(model, "is_quantized", False):
        raise ValueError("Quantized models are unsupported")
    if getattr(stack.config, "use_sliding_window", False) or any(
            getattr(layer, "attention_type", "full_attention") != "full_attention" for layer in stack.layers):
        raise ValueError("Mixed/sliding attention masks need a separate Wanda replay adapter")
    if len({parameter.device for parameter in model.parameters()}) != 1:
        raise ValueError("Use a single-device model; distributed/offloaded layouts are unsupported")
    groups = []
    seen = set()
    for index, layer in enumerate(stack.layers):
        names = list(stack.projections)
        modules = dict(layer.named_modules())
        group = {}
        for name in names:
            module = modules.get(name)
            if type(module) is not torch.nn.Linear or not module.weight.is_floating_point():
                raise ValueError(f"Unsupported Wanda projection: {index}.{name}")
            if id(module.weight) in seen:
                raise ValueError("Shared projection weights are unsupported")
            seen.add(id(module.weight))
            group[f"{stack.prefix}.{index}.{name}"] = module
        if {name for name, module in modules.items() if isinstance(module, torch.nn.Linear)} != set(names):
            raise ValueError("Unexpected decoder projections; add an explicit architecture adapter")
        groups.append(group)
    return groups


def count_nonzero(tensor, chunk_elements=1 << 24):
    """Nonzero count in chunks: a single count over a large embedding allocates
    a full-size int64 temporary (4 GiB for a 7B vocabulary) and can OOM."""
    flat = tensor.detach().reshape(-1)
    return sum(int(torch.count_nonzero(flat[start:start + chunk_elements]))
               for start in range(0, flat.numel(), chunk_elements))


def model_cost(model, groups=None):
    """Count actual dense tensor storage and nonzeros separately, including ties."""
    groups = groups if groups is not None else projection_layers(model)
    parameters = list(model.parameters())
    tensors = parameters + list(model.buffers())
    storage_bytes = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        storage_bytes[key] = storage.nbytes()
    projection_weights = [module.weight for group in groups for module in group.values()]
    return {
        "parameter_count": sum(t.numel() for t in parameters),
        "nonzero_parameter_count": sum(count_nonzero(t) for t in parameters),
        "parameter_bytes": sum(t.numel() * t.element_size() for t in parameters),
        "resident_tensor_storage_bytes": sum(storage_bytes.values()),
        "prunable_parameter_count": sum(t.numel() for t in projection_weights),
        "prunable_nonzero_count": sum(count_nonzero(t) for t in projection_weights),
        "storage_format": "dense",
    }


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, tuple):
        return tuple(_move(item, device) for item in value)
    if isinstance(value, list):
        return [_move(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError(f"Unsupported decoder argument type: {type(value).__name__}")


class _Captured(Exception):
    pass


def validate_calibration(model, stack, batches):
    """Check calibration batches for ``stack``; returns them as a nonempty list."""
    batches = list(batches)
    if not batches:
        raise ValueError("Calibration batches must be nonempty")
    text_config = getattr(model.config, "text_config", model.config)
    limit = getattr(text_config, "max_position_embeddings", None)
    for batch in batches:
        if set(batch) - stack.inputs or not BASE_INPUTS <= set(batch):
            raise ValueError("Calibration requires input_ids and attention_mask; no cache or labels")
        ids, mask = batch["input_ids"], batch["attention_mask"]
        if ids.ndim != 2 or ids.shape != mask.shape or not ((mask == 0) | (mask == 1)).all() or not mask.bool().any(dim=1).all():
            raise ValueError("Calibration requires matching [batch, tokens] inputs and binary nonempty masks")
        if limit is not None and ids.shape[1] > limit:
            raise ValueError("Calibration exceeds context length; truncation is not allowed")
    return batches


def capture_block_inputs(model, stack, batches):
    """Inputs of the stack's first block per batch, on CPU: ([(hidden, kwargs)], token masks).

    Masks are None for packed stacks (no padding: every token counts).
    """
    device = next(model.parameters()).device
    cached = []

    def capture(module, args, kwargs):
        if args:
            if len(args) != 1:
                raise ValueError("Unexpected positional decoder arguments")
            hidden = args[0]
        else:
            kwargs = dict(kwargs)
            hidden = kwargs.pop("hidden_states")
        cached.append((hidden.detach().cpu(), _move(kwargs, "cpu")))
        raise _Captured()

    handle = stack.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        for batch in batches:
            try:
                model(**_move(batch, device), use_cache=False)
            except _Captured:
                pass
    finally:
        handle.remove()
    if len(cached) != len(batches):
        raise ValueError("Calibration failed to capture every batch")
    masks = [None if stack.packed else batch["attention_mask"].bool().cpu() for batch in batches]
    return cached, masks


def collect_projection_inputs(layer, group, cached, masks, on_input):
    """Run ``layer`` on every cached batch; call ``on_input(name, rows)`` with each projection's
    real (unpadded) input rows as float32 [tokens, width]. Every projection must run once per batch."""
    device = next(layer.parameters()).device
    calls = {name: 0 for name in group}
    current = {"mask": None}

    def hook_for(name):
        def collect(module, args, kwargs):
            value = args[0] if args else kwargs["input"]
            mask = current["mask"]
            if mask is None:
                if value.ndim != 2:
                    raise ValueError("Unexpected packed projection input shape")
                real = value.detach().float()
            else:
                if value.shape[:2] != mask.shape or value.ndim != 3:
                    raise ValueError("Unexpected projection input shape")
                real = value.detach()[mask].float()
            if not torch.isfinite(real).all():
                raise ValueError("Non-finite calibration activation")
            on_input(name, real)
            calls[name] += 1
        return collect

    handles = []
    try:
        for name, module in group.items():
            handles.append(module.register_forward_pre_hook(hook_for(name), with_kwargs=True))
        for (hidden, kwargs), mask in zip(cached, masks, strict=True):
            current["mask"] = None if mask is None else mask.to(device)
            layer(hidden.to(device), **_move(kwargs, device))
    finally:
        for handle in handles:
            handle.remove()
    if any(count != len(cached) for count in calls.values()):
        raise ValueError("Missing or repeated projection during calibration")


def propagate_block(layer, cached):
    """Outputs of ``layer`` for every cached batch (CPU), keeping the block kwargs."""
    device = next(layer.parameters()).device
    updated = []
    for hidden, kwargs in cached:
        output = layer(hidden.to(device), **_move(kwargs, device))
        next_hidden = output[0] if isinstance(output, tuple) else output
        updated.append((next_hidden.detach().cpu(), kwargs))
    return updated


def resolve_layer_sparsities(sparsity, layer_count):
    """One sparsity per block: a scalar applies to every block; a list/tuple gives each block's."""
    values = list(sparsity) if isinstance(sparsity, (list, tuple)) else [sparsity] * layer_count
    if len(values) != layer_count:
        raise ValueError(f"Expected {layer_count} per-layer sparsities, got {len(values)}")
    for value in values:
        _check_sparsity(value)
    return values


def projection_layer_sizes(groups):
    """Prunable weight elements per block (the weights of a model-level budget)."""
    return [sum(module.weight.numel() for module in group.values()) for group in groups]


def band_sparsities(layer_sizes, sparsity, band, band_sparsity):
    """Per-layer sparsities at an unchanged model-level budget.

    Blocks ``band = (start, stop)`` (stop exclusive) get ``band_sparsity``; every other
    block gets one common sparsity chosen so the size-weighted mean equals ``sparsity``.
    Refuses profiles that would need an outside sparsity outside [0, 1].
    """
    _check_sparsity(sparsity)
    _check_sparsity(band_sparsity)
    sizes = list(layer_sizes)
    if not sizes or any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("layer_sizes must be positive integers")
    start, stop = band
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(sizes) or stop - start == len(sizes):
        raise ValueError(f"band must be a proper sub-range of 0..{len(sizes)}")
    inside = sum(sizes[start:stop])
    outside = sum(sizes) - inside
    other = (sparsity * sum(sizes) - band_sparsity * inside) / outside
    if not -1e-12 <= other <= 1 + 1e-12:
        raise ValueError(f"Band profile needs outside sparsity {other:.4f}, outside [0, 1]")
    other = min(max(other, 0.), 1.)
    return [band_sparsity if start <= index < stop else other for index in range(len(sizes))]


class SequentialPruning:
    """One pruning point per context; CPU backups restore weights even on failure.

    Calibration batches contain input_ids, binary attention_mask and optional
    position_ids (plus image inputs for vision-language stacks), on the model device. Activations/decoder kwargs are cached on
    CPU; only one batch and one block's statistics need accelerator memory. Subclasses
    define the per-block statistics and the per-matrix pruning rule; ``sparsity`` is a
    scalar or one value per block (``band_sparsities``).
    """

    method = None

    def __init__(self, model, part="language"):
        if model.training:
            raise ValueError(f"{type(self).__name__} requires an eval model")
        self.model = model
        self.part = part
        self.stack = decoder_stack(model, part)
        self.groups = projection_layers(model, part)
        self.backups = []
        self.active = False
        self.applied = False
        self.report = None

    def __enter__(self):
        if self.active or self.applied:
            raise RuntimeError(f"Use a fresh {type(self).__name__} context for each budget")
        self.active = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        with torch.no_grad():
            for module, original in reversed(self.backups):
                module.weight.copy_(original.to(module.weight.device))
        self.backups.clear()
        self.active = False
        return False

    def layer_sizes(self):
        return projection_layer_sizes(self.groups)

    @contextmanager
    def dense_layers(self, layer_indices):
        """Temporarily put the original weights back into the given decoder layers of an
        applied pruning (localization by restoration); the pruned weights return on exit."""
        if not (self.active and self.applied):
            raise RuntimeError("dense_layers needs an applied, active pruning context")
        indices = sorted(set(layer_indices))
        if any(type(i) is not int or not 0 <= i < len(self.groups) for i in indices):
            raise ValueError(f"Layer indices must be integers in 0..{len(self.groups) - 1}")
        modules = {id(m) for i in indices for m in self.groups[i].values()}
        originals = [(module, original) for module, original in self.backups if id(module) in modules]
        pruned = []
        try:
            with torch.no_grad():
                for module, original in originals:
                    pruned.append((module, module.weight.detach().cpu().clone()))
                    module.weight.copy_(original.to(module.weight.device))
            yield indices
        finally:
            with torch.no_grad():
                for module, weight in reversed(pruned):
                    module.weight.copy_(weight.to(module.weight.device))

    # Subclass interface -------------------------------------------------------------
    def _validated_protection(self, protected, sparsities):
        if protected is not None:
            raise ValueError(f"{type(self).__name__} does not support protected lines")
        return None

    def _method_name(self, protected):
        return self.method

    def _statistics(self, group, device):
        raise NotImplementedError

    def _accumulate(self, statistics, name, real):
        raise NotImplementedError

    def _prune(self, name, module, statistics, sparsity, protected):
        """Prune ``module`` in place; return (selected zero elements, extra report fields)."""
        raise NotImplementedError

    def _report_extra(self, report, protected):
        return {}

    @torch.no_grad()
    def apply(self, batches, sparsity, protected=None):
        """Prune once at ``sparsity`` (scalar or one value per block)."""
        if not self.active or self.applied:
            raise RuntimeError(f"Apply once inside a {type(self).__name__} context")
        # Validate before any forward or mutation, including empty calibration.
        sparsities = resolve_layer_sparsities(sparsity, len(self.groups))
        protected = self._validated_protection(protected, sparsities)
        batches = validate_calibration(self.model, self.stack, batches)
        self.applied = True
        method = self._method_name(protected)
        if all(value == 0 for value in sparsities):
            self.report = {"method": method, "requested_sparsity": sparsity, "projections": []}
            return self.report
        device = next(self.model.parameters()).device
        cached, masks = capture_block_inputs(self.model, self.stack, batches)
        del batches
        report = []
        for layer, group, layer_sparsity in zip(self.stack.layers, self.groups, sparsities, strict=True):
            statistics = self._statistics(group, device)
            collect_projection_inputs(layer, group, cached, masks,
                                      lambda name, real: self._accumulate(statistics, name, real))
            for name, module in group.items():
                self.backups.append((module, module.weight.detach().cpu().clone()))
                removed, extra = self._prune(name, module, statistics, layer_sparsity, protected)
                statistics.pop(name, None)
                digest = hashlib.sha256(module.weight.eq(0).cpu().numpy().tobytes()).hexdigest()
                report.append({"module": name, "weight_elements": module.weight.numel(), "selected_zero_elements": removed,
                               "nonzero_elements": count_nonzero(module.weight), "zero_pattern_sha256": digest, **extra})
            del statistics
            # The next block sees the effect of every already-pruned block.
            cached = propagate_block(layer, cached)
        self.report = {"method": method, "requested_sparsity": sparsity, "part": self.part, "projections": report,
                       "padding": "excluded", "calibration": "sequential_blocks", **self._report_extra(report, protected)}
        if isinstance(sparsity, (list, tuple)):
            sizes = self.layer_sizes()
            self.report["layer_sparsities"] = list(sparsities)
            self.report["size_weighted_requested_sparsity"] = sum(s * n for s, n in zip(sparsities, sizes)) / sum(sizes)
        return self.report


class WandaPruning(SequentialPruning):
    """Row-wise Wanda (|weight| * input L2 norm); optional ``ProtectedLines`` protection."""

    method = "wanda_sequential_v1"

    def _validated_protection(self, protected, sparsities):
        if protected is None:
            return None
        if not isinstance(protected, Mapping):
            raise ValueError("protected must map projection names to ProtectedLines")
        modules = {name: (module, sparsities[index]) for index, group in enumerate(self.groups)
                   for name, module in group.items()}
        unknown = sorted(set(protected) - set(modules))
        if unknown:
            raise ValueError(f"Unknown protected projections: {unknown[:3]}")
        for name, lines in protected.items():
            if not isinstance(lines, ProtectedLines):
                raise ValueError(f"Protection for {name} must be ProtectedLines")
            module, layer_sparsity = modules[name]
            shape = tuple(module.weight.shape)
            count = math.floor(shape[1] * layer_sparsity + 1e-10)
            _check_protected_budget(shape, lines, count, name)
        return dict(protected)

    def _method_name(self, protected):
        return "wanda_sequential_v1" if protected is None else "wanda_sequential_protected_v1"

    def _statistics(self, group, device):
        return {name: torch.zeros(module.in_features, device=device, dtype=torch.float32) for name, module in group.items()}

    def _accumulate(self, statistics, name, real):
        statistics[name].add_(real.square().sum(dim=0))

    def _prune(self, name, module, statistics, sparsity, protected):
        norm = statistics[name].sqrt()
        if protected is None:
            # Limit temporary ranking memory to 128 output rows.
            removed = 0
            for start in range(0, module.out_features, 128):
                weight = module.weight[start:start + 128]
                indices = wanda_indices(weight, norm, sparsity)
                weight.scatter_(1, indices, 0)
                removed += indices.numel()
            return removed, {}
        lines = protected.get(name, ProtectedLines())
        selected, reallocated = protected_wanda_selection(module.weight, norm, sparsity, lines)
        module.weight.masked_fill_(selected, 0)
        removed = int(selected.sum())
        del selected
        return removed, {"protected_elements": lines.count(tuple(module.weight.shape)), "reallocated_elements": reallocated}

    def _report_extra(self, report, protected):
        extra = {"ranking": "per_output_row_stable"}
        if protected is not None:
            extra["protection"] = {
                "budget_matching": "per_matrix_equal_to_plain_wanda",
                "reallocation": "lowest_wanda_metric_within_matrix_row_major_ties",
                "protected_projections": len(protected),
                "protected_elements": sum(item["protected_elements"] for item in report),
                "reallocated_elements": sum(item["reallocated_elements"] for item in report),
            }
        return extra
