"""Calibration-free, reversible weight compression on the Wanda projection adapters.

* ``MagnitudePruning``: zero the smallest |w| within each output row (Wanda's
  comparison group with unit input norms, so the two differ only in the activation term).
* ``RoundToNearest``: simulated weight-only quantization (asymmetric min-max per group of
  ``group_size`` consecutive input channels, round to nearest, dequantize in place).
  Storage stays dense floating point; this measures the error, not memory savings.

Both act on ``projection_layers(model, part)`` (same parts as ``WandaPruning``), keep CPU
backups and restore the original weights when the context exits, even on failure.
"""
from __future__ import annotations

import hashlib
import math

import torch

from .wanda import projection_layers, wanda_indices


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
                           "nonzero_elements": int(torch.count_nonzero(module.weight)), "zero_pattern_sha256": digest})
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
