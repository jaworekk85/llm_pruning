"""Calibration-free, reversible weight compression on the Wanda projection adapters.

* ``MagnitudePruning``: zero the smallest |w| within each output row (Wanda's
  comparison group with unit input norms, so the two differ only in the activation term).
* ``RoundToNearest``: simulated weight-only quantization (asymmetric min-max per group of
  ``group_size`` consecutive input channels, round to nearest, dequantize in place).
  Storage stays dense floating point; this measures the error, not memory savings.
* ``ActivationAwareQuantization`` (AWQ-style, needs calibration): per projection, scale input
  channels by s = mean|x|^alpha before RTN and undo it after, i.e. effective weight
  Q(W diag(s)) diag(1/s); alpha is chosen on a grid to minimise the projection's output
  error on calibration inputs (alpha = 0 is plain RTN). Inputs come from the unquantized
  model block by block, as in AWQ. Simplified: per-projection scales (AWQ shares them across
  projections reading the same input, to fuse into the preceding norm) and no clipping search.
* ``MatchedNoise``: control for quantization. Gaussian noise whose L2 norm in every
  (row, input group) block equals that block's RTN error at the same bit width: the same
  error magnitudes as RTN, random direction.

All act on ``projection_layers(model, part)`` (same parts as ``WandaPruning``), keep CPU
backups and restore the original weights when the context exits, even on failure.
"""
from __future__ import annotations

import hashlib
import math

import torch

from .wanda import (count_nonzero, capture_block_inputs, collect_projection_inputs, decoder_stack, projection_layers,
                    propagate_block, validate_calibration, wanda_indices)


class _ReversibleWeights:
    method = "abstract"

    def __init__(self, model, part="language"):
        if model.training:
            raise ValueError("Weight compression requires an eval model")
        self.model = model
        self.part = part
        self.groups = projection_layers(model, part)
        self.backups = []
        self.active = False
        self.applied = False
        self.report = None

    def __enter__(self):
        if self.active or self.applied:
            raise RuntimeError("Use a fresh context for each compression level")
        self.active = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        with torch.no_grad():
            for module, original in reversed(self.backups):
                module.weight.copy_(original.to(module.weight.device))
        self.backups.clear()
        self.active = False
        return False

    def _start(self):
        if not self.active or self.applied:
            raise RuntimeError("Apply once inside a fresh context")
        self.applied = True

    def _modules(self):
        for group in self.groups:
            yield from self._modules_of(group)

    def _modules_of(self, group):
        for name, module in group.items():
            self.backups.append((module, module.weight.detach().cpu().clone()))
            yield name, module


class MagnitudePruning(_ReversibleWeights):
    method = "magnitude_per_row_v1"

    @torch.no_grad()
    def apply(self, sparsity):
        wanda_indices(torch.ones(1, 1), torch.ones(1), sparsity)  # Validate before mutation.
        self._start()
        report = []
        for name, module in self._modules():
            ones = torch.ones(module.in_features, device=module.weight.device)
            removed = 0
            for start in range(0, module.out_features, 128):
                weight = module.weight[start:start + 128]
                indices = wanda_indices(weight, ones, sparsity)
                weight.scatter_(1, indices, 0)
                removed += indices.numel()
            digest = hashlib.sha256(module.weight.eq(0).cpu().numpy().tobytes()).hexdigest()
            report.append({"module": name, "weight_elements": module.weight.numel(), "selected_zero_elements": removed,
                           "nonzero_elements": count_nonzero(module.weight), "zero_pattern_sha256": digest})
        self.report = {"method": self.method, "part": self.part, "requested_sparsity": sparsity,
                       "ranking": "per_output_row_stable_abs_weight", "projections": report}
        return self.report


def quantize_rtn(weight, bits, group_size):
    """Asymmetric min-max round-to-nearest per input-channel group; returns a dequantized copy."""
    if type(bits) is not int or not 2 <= bits <= 8:
        raise ValueError("bits must be an integer in [2, 8]")
    if type(group_size) is not int or group_size <= 0 or weight.ndim != 2 or weight.shape[1] % group_size:
        raise ValueError("group_size must be a positive divisor of the input width")
    levels = 2 ** bits - 1
    w = weight.detach().float().reshape(weight.shape[0], -1, group_size)
    low, high = w.amin(dim=-1, keepdim=True), w.amax(dim=-1, keepdim=True)
    scale = ((high - low) / levels).clamp_min(1e-8)
    zero = torch.round(-low / scale)
    q = torch.clamp(torch.round(w / scale) + zero, 0, levels)
    return ((q - zero) * scale).reshape(weight.shape).to(weight.dtype)


class RoundToNearest(_ReversibleWeights):
    method = "rtn_asymmetric_group_v1"

    @torch.no_grad()
    def apply(self, bits, group_size=128):
        quantize_rtn(torch.zeros(1, group_size), bits, group_size)  # Validate before mutation.
        for group in self.groups:
            for name, module in group.items():
                if module.in_features % group_size:
                    raise ValueError(f"group_size {group_size} does not divide {name} input width {module.in_features}")
        self._start()
        report = []
        for name, module in self._modules():
            original = module.weight.detach().float().clone()  # .float() aliases float32 weights
            for start in range(0, module.out_features, 512):
                rows = slice(start, start + 512)
                module.weight[rows] = quantize_rtn(module.weight[rows], bits, group_size)
            error = (module.weight.float() - original).norm() / original.norm().clamp_min(1e-12)
            if not math.isfinite(float(error)):
                raise ValueError(f"Non-finite quantization error in {name}")
            report.append({"module": name, "weight_elements": module.weight.numel(),
                           "relative_frobenius_error": float(error)})
            del original
        self.report = {"method": self.method, "part": self.part, "bits": bits, "group_size": group_size,
                       "storage_format": "dense_dequantized", "projections": report}
        return self.report


def _awq_scales(mean_abs, alpha):
    scales = mean_abs.clamp_min(1e-4).pow(alpha)
    return scales / (scales.max() * scales.min()).sqrt()


def awq_search(weight, inputs, mean_abs, bits, group_size, grid=20):
    """(dequantized weight, alpha, output error, RTN error) minimising ||X W^T - X W_q^T||^2."""
    w = weight.detach().float()
    x = inputs.float()
    reference = x @ w.T
    best = None
    rtn_error = None
    for step in range(grid):
        alpha = step / grid
        scales = _awq_scales(mean_abs.float(), alpha)
        candidate = quantize_rtn(w * scales, bits, group_size) / scales
        error = float((x @ candidate.T - reference).square().sum())
        if step == 0:
            rtn_error = error
        if best is None or error < best[2]:
            best = (candidate, alpha, error)
    return best[0].to(weight.dtype), best[1], best[2], rtn_error


class ActivationAwareQuantization(_ReversibleWeights):
    method = "awq_style_per_projection_v1"

    @torch.no_grad()
    def apply(self, batches, bits, group_size=128, *, grid=20, max_rows=2048, seed=0):
        quantize_rtn(torch.zeros(1, group_size), bits, group_size)  # Validate before any forward.
        if type(grid) is not int or grid < 1 or type(max_rows) is not int or max_rows < 1:
            raise ValueError("grid and max_rows must be positive integers")
        for group in self.groups:
            for name, module in group.items():
                if module.in_features % group_size:
                    raise ValueError(f"group_size {group_size} does not divide {name} input width {module.in_features}")
        stack = decoder_stack(self.model, self.part)
        batches = validate_calibration(self.model, stack, batches)
        self._start()
        cached, masks = capture_block_inputs(self.model, stack, batches)
        del batches
        generator = torch.Generator().manual_seed(seed)
        per_batch = math.ceil(max_rows / len(cached))
        report = []
        for layer, group in zip(stack.layers, self.groups, strict=True):
            sums = {name: 0 for name in group}
            counts = {name: 0 for name in group}
            samples = {name: [] for name in group}

            def observe(name, rows):
                sums[name] = sums[name] + rows.abs().sum(dim=0)
                counts[name] += rows.shape[0]
                take = torch.randperm(rows.shape[0], generator=generator)[:per_batch].to(rows.device)
                samples[name].append(rows[take])

            collect_projection_inputs(layer, group, cached, masks, observe)
            # AWQ: the next block sees unquantized outputs; quantize this block afterwards.
            cached = propagate_block(layer, cached)
            for name, module in self._modules_of(group):
                inputs = torch.cat(samples[name])[:max_rows]
                weight, alpha, error, rtn_error = awq_search(module.weight, inputs, sums[name] / counts[name], bits,
                                                             group_size, grid)
                module.weight.copy_(weight)
                report.append({"module": name, "alpha": alpha, "output_error": error, "rtn_output_error": rtn_error,
                               "calibration_rows": int(inputs.shape[0])})
                del inputs
        self.report = {"method": self.method, "part": self.part, "bits": bits, "group_size": group_size, "grid": grid,
                       "max_rows": max_rows, "storage_format": "dense_dequantized", "projections": report,
                       "mean_error_ratio_vs_rtn": sum(p["output_error"] / max(p["rtn_output_error"], 1e-30)
                                                      for p in report) / len(report)}
        return self.report


def matched_noise(weight, bits, group_size, generator):
    """Weight plus Gaussian noise matching the RTN error norm of each (row, input group) block."""
    w = weight.detach().float()
    error = (quantize_rtn(w, bits, group_size) - w).reshape(w.shape[0], -1, group_size)
    noise = torch.randn(error.shape, generator=generator, dtype=torch.float32).to(w.device)
    target = error.norm(dim=-1, keepdim=True)
    noise = noise * (target / noise.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    return (w + noise.reshape(w.shape)).to(weight.dtype)


class MatchedNoise(_ReversibleWeights):
    method = "rtn_matched_gaussian_noise_v1"

    @torch.no_grad()
    def apply(self, bits, group_size=128, *, seed=0):
        quantize_rtn(torch.zeros(1, group_size), bits, group_size)  # Validate before mutation.
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        for group in self.groups:
            for name, module in group.items():
                if module.in_features % group_size:
                    raise ValueError(f"group_size {group_size} does not divide {name} input width {module.in_features}")
        self._start()
        generator = torch.Generator().manual_seed(seed)
        report = []
        for name, module in self._modules():
            original = module.weight.detach().float().clone()
            module.weight.copy_(matched_noise(module.weight, bits, group_size, generator))
            error = (module.weight.float() - original).norm() / original.norm().clamp_min(1e-12)
            report.append({"module": name, "relative_frobenius_error": float(error)})
            del original
        self.report = {"method": self.method, "part": self.part, "matched_bits": bits, "group_size": group_size,
                       "seed": seed, "projections": report}
        return self.report
