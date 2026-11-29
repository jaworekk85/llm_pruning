"""Component-protected Wanda: map component IDs to weight lines and build controls.

A query head owns its ``q_proj`` output rows and ``o_proj`` input columns; with
``shared_kv="protect"`` it also keeps the ``k_proj``/``v_proj`` rows of its
(possibly shared, GQA) key/value head. An MLP group owns its ``gate_proj`` and
``up_proj`` output rows and ``down_proj`` input columns. Biases, norms and
embeddings are never pruned by Wanda. Protection is selection-agnostic: which
components to protect is decided elsewhere (on discovery data only).
"""
from __future__ import annotations

from collections import defaultdict
import time

import torch

from .causal_evaluation import build_conditions
from .components import ComponentRegistry
from .wanda import ProtectedLines, WandaPruning, model_cost


SHARED_KV_POLICIES = {"protect", "ignore"}


def _attention_layout(registry: ComponentRegistry):
    config = registry.model.config
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // heads
    if heads % kv_heads:
        raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
    return heads, kv_heads, head_dim


def component_weight_lines(registry: ComponentRegistry, components, *, shared_kv: str = "protect"):
    """Return ``{projection name: ProtectedLines}`` for the selected components."""
    if shared_kv not in SHARED_KV_POLICIES:
        raise ValueError(f"shared_kv must be one of {sorted(SHARED_KV_POLICIES)}")
    specs = list(dict.fromkeys(registry.resolve(value) for value in components))
    heads, kv_heads, head_dim = _attention_layout(registry)
    modules = dict(registry.model.named_modules())
    rows, columns = defaultdict(set), defaultdict(set)
    for spec in specs:
        component = spec.component_id
        prefix = f"model.layers.{component.layer}"
        channels = range(spec.channel_start, spec.channel_stop)
        if component.kind == "attention_head":
            rows[f"{prefix}.self_attn.q_proj"].update(channels)
            columns[f"{prefix}.self_attn.o_proj"].update(channels)
            if shared_kv == "protect":
                group = component.index // (heads // kv_heads)
                kv_rows = range(group * head_dim, (group + 1) * head_dim)
                rows[f"{prefix}.self_attn.k_proj"].update(kv_rows)
                rows[f"{prefix}.self_attn.v_proj"].update(kv_rows)
        else:
            rows[f"{prefix}.mlp.gate_proj"].update(channels)
            rows[f"{prefix}.mlp.up_proj"].update(channels)
            columns[f"{prefix}.mlp.down_proj"].update(channels)
    expected_rows = {"q_proj": heads * head_dim, "k_proj": kv_heads * head_dim, "v_proj": kv_heads * head_dim}
    lines = {}
    for name in sorted(set(rows) | set(columns)):
        module = modules.get(name)
        if module is None:
            raise ValueError(f"Missing projection {name}")
        suffix = name.rsplit(".", 1)[-1]
        if suffix in expected_rows and module.out_features != expected_rows[suffix]:
            raise ValueError(f"Unsupported attention projection layout: {name}")
        lines[name] = ProtectedLines(tuple(rows[name]), tuple(columns[name]))
        lines[name].check(tuple(module.weight.shape))
    return lines


def protected_footprint(registry: ComponentRegistry, lines):
    """Protected weight entries per projection and in total (dense element counts)."""
    modules = dict(registry.model.named_modules())
    per_projection = {name: value.count(tuple(modules[name].weight.shape)) for name, value in lines.items()}
    return {"protected_weight_elements": sum(per_projection.values()), "per_projection": per_projection}


def protection_conditions(registry: ComponentRegistry, selected, *, seed=0, repeats=3,
                          strategies=("random", "layer_cost_matched"), shared_kv="protect"):
    """Selected protection, an unprotected condition and disjoint random protection controls.

    ``unprotected`` protects nothing (plain Wanda zero pattern). Controls reuse the causal
    mask sampler: same component kinds and, for ``layer_cost_matched``, the same
    layers and channel cost. Footprints are reported because shared GQA key/value
    rows can make equally sized selections protect different numbers of weights.
    """
    conditions, sampling = build_conditions(
        registry, selected, seed=seed, repeats=repeats, strategies=strategies, return_sampling=True,
    )
    conditions = {"unprotected": conditions.pop("baseline"), **conditions}
    footprints = {}
    for name, components in conditions.items():
        footprint = protected_footprint(registry, component_weight_lines(registry, components, shared_kv=shared_kv))
        footprints[name] = {"component_count": len(components),
                            "protected_weight_elements": footprint["protected_weight_elements"]}
    return {"conditions": conditions, "sampling": sampling, "footprints": footprints,
            "shared_kv": shared_kv, "seed": seed}


def _sync(model):
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_protection_conditions(registry: ComponentRegistry, conditions, batches, sparsity, evaluate, *,
                              shared_kv="protect"):
    """Prune once per condition at one budget, call ``evaluate(name)``, then restore.

    Every condition uses the same calibration batches and requested sparsity; all
    are checked to select identical zero counts in every projection (natural zeros
    in the dense weights may still make nonzero counts differ slightly).
    ``evaluate`` is task-agnostic and must return a JSON-serializable result.
    Infeasible protections fail before mutating weights (see ProtectedLines).
    """
    if not conditions or not callable(evaluate):
        raise ValueError("Provide nonempty conditions and an evaluate callable")
    model = registry.model
    lines = {name: component_weight_lines(registry, components, shared_kv=shared_kv)
             for name, components in conditions.items()}
    batches = list(batches)
    results = []
    for name, components in conditions.items():
        with WandaPruning(model) as pruning:
            _sync(model)
            started = time.perf_counter()
            report = pruning.apply(batches, sparsity, protected=lines[name])
            _sync(model)
            pruning_seconds = time.perf_counter() - started
            cost = model_cost(model, pruning.groups)
            started = time.perf_counter()
            result = evaluate(name)
            _sync(model)
            evaluation_seconds = time.perf_counter() - started
        protection = report.get("protection", {})
        selected_zeros = {item["module"]: item["selected_zero_elements"] for item in report["projections"]}
        results.append({"condition": name, "selected_zero_elements": selected_zeros, "components": list(components), "requested_sparsity": sparsity,
                        "protected_weight_elements": protection.get("protected_elements", 0),
                        "reallocated_elements": protection.get("reallocated_elements", 0),
                        "cost": cost, "pruning_seconds": pruning_seconds,
                        "evaluation_seconds": evaluation_seconds, "result": result})
    if any(item["selected_zero_elements"] != results[0]["selected_zero_elements"] for item in results):
        raise ValueError("Protection conditions did not select matched per-projection budgets")
    for item in results:
        item.pop("selected_zero_elements")
    return results
