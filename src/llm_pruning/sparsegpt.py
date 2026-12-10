"""Reversible sequential SparseGPT (unstructured) on the Wanda projection adapters.

Reimplements the one-shot OBS-style pruning of Frantar & Alistarh (2023,
"SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot";
reference code IST-DASLab/sparsegpt, Apache-2.0), without vendoring it:

- per projection, H = sum over real (unpadded) calibration tokens of x x^T (float32);
- dead inputs (zero diagonal) get H_ii = 1 and their weights are zeroed;
- damping ``damping * mean(diag H)`` on the diagonal (escalated 10x per failed
  factorization, up to 3 times, and reported); upper Cholesky factor of H^-1;
- columns are processed in blocks of ``block_size``; within a block the mask removes
  exactly floor(rows * block_columns * sparsity) entries with the lowest
  w^2 / [H^-1]_jj^2 (ties: lower flat index first), and each removal's error is
  propagated to the remaining columns (the weights that stay are updated).

Calibration and propagation are the shared ``SequentialPruning`` loop: the next block
sees the already-pruned blocks. Unlike Wanda the surviving weights change, so the
report hashes the zero pattern and records the relative reconstruction change of
the matrix. No structured (n:m) masks, no quantization, no sparse kernels.
"""
from __future__ import annotations

import math

import torch

from .wanda import SequentialPruning, _check_sparsity


def sparsegpt_prune_(weight, hessian, sparsity, *, block_size=128, damping=.01, retries=3, stats=None):
    """Prune ``weight`` [rows, columns] in place with Hessian ``hessian`` [columns, columns].

    ``hessian`` is used as scratch space (modified). Relative damping escalates 10x per
    failed Cholesky step, at most ``retries`` times; ``stats["damping_used"]`` records it.
    Returns the number of entries selected
    for removal (dead input columns are zeroed in addition and show up in nonzero counts).
    """
    _check_sparsity(sparsity)
    if type(block_size) is not int or block_size <= 0 or type(retries) is not int or retries < 0:
        raise ValueError("block_size must be a positive integer and retries nonnegative")
    if isinstance(damping, bool) or not isinstance(damping, (int, float)) or not math.isfinite(damping) or damping <= 0:
        raise ValueError("damping must be positive and finite")
    rows, columns = weight.shape
    if hessian.shape != (columns, columns) or not torch.isfinite(hessian).all():
        raise ValueError("Expected a finite [columns, columns] Hessian")
    work = weight.detach().float().clone()
    if not torch.isfinite(work).all():
        raise ValueError("SparseGPT weights must be finite")
    if sparsity == 0:
        return 0
    h = hessian
    diagonal = torch.arange(columns, device=h.device)
    dead = torch.diag(h) == 0
    h[dead, dead] = 1
    work[:, dead] = 0
    scale = float(torch.mean(torch.diag(h)))
    inverse, applied = None, 0.
    for attempt in range(retries + 1):
        # Few calibration tokens and outlier channels make H ill-conditioned; escalate
        # damping by 10x per failed factorization and record the value used.
        target = damping * 10 ** attempt
        h[diagonal, diagonal] += (target - applied) * scale
        applied = target
        factor, info = torch.linalg.cholesky_ex(h)
        if int(info):
            continue
        candidate = torch.cholesky_inverse(factor)
        del factor
        candidate, info = torch.linalg.cholesky_ex(candidate, upper=True)
        if not int(info) and torch.isfinite(candidate).all():
            inverse = candidate
            break
        del candidate
    if inverse is None:
        raise ValueError(f"Hessian factorization failed up to damping {applied:g}")
    if stats is not None:
        stats["damping_used"] = applied
    removed = 0
    for first in range(0, columns, block_size):
        last = min(first + block_size, columns)
        block = work[:, first:last].clone()
        kept = torch.zeros_like(block)
        errors = torch.zeros_like(block)
        inverse_block = inverse[first:last, first:last]
        score = block.square() / torch.diag(inverse_block).reshape(1, -1).square()
        count = math.floor(block.numel() * sparsity + 1e-10)
        mask = torch.zeros(block.shape, dtype=torch.bool, device=block.device)
        if count:
            mask.view(-1)[torch.argsort(score.flatten(), stable=True)[:count]] = True
        removed += count
        for index in range(last - first):
            column = block[:, index]
            pruned = column.masked_fill(mask[:, index], 0)
            kept[:, index] = pruned
            error = (column - pruned) / inverse_block[index, index]
            block[:, index:] -= error.unsqueeze(1) @ inverse_block[index, index:].unsqueeze(0)
            errors[:, index] = error
        work[:, first:last] = kept
        work[:, last:] -= errors @ inverse[first:last, last:]
    if not torch.isfinite(work).all():
        raise ValueError("SparseGPT produced non-finite weights")
    weight.copy_(work.to(weight.dtype))
    return removed


class SparseGPTPruning(SequentialPruning):
    """Sequential SparseGPT; use like ``WandaPruning`` (one ``apply`` per context)."""

    method = "sparsegpt_sequential_v1"

    def __init__(self, model, part="language", *, block_size=128, damping=.01):
        super().__init__(model, part)
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if isinstance(damping, bool) or not isinstance(damping, (int, float)) or not math.isfinite(damping) or damping <= 0:
            raise ValueError("damping must be positive and finite")
        self.block_size = block_size
        self.damping = damping

    def _statistics(self, group, device):
        return {name: torch.zeros(module.in_features, module.in_features, device=device, dtype=torch.float32)
                for name, module in group.items()}

    def _accumulate(self, statistics, name, real):
        statistics[name].addmm_(real.T, real)

    def _prune(self, name, module, statistics, sparsity, protected):
        before = module.weight.detach().float()
        norm = float(before.norm())
        stats = {"damping_used": None}
        try:
            removed = sparsegpt_prune_(module.weight, statistics[name], sparsity, block_size=self.block_size,
                                       damping=self.damping, stats=stats)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        change = float((module.weight.detach().float() - before).norm()) / norm if norm else 0.
        return removed, {"relative_weight_change": change, **stats}

    def _report_extra(self, report, protected):
        used = [item["damping_used"] for item in report if item["damping_used"] is not None]
        return {"ranking": "per_column_block_w2_over_hinv_diag2", "block_size": self.block_size,
                "damping": self.damping, "damping_escalated_projections": sum(d > self.damping for d in used),
                "max_damping_used": max(used, default=None), "weight_update": "obs_error_propagation"}
