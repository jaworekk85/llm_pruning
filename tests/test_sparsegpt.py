"""Offline SparseGPT checks: identity-Hessian reference, fixed-mask reconstruction, restoration."""
import pytest
import torch

from llm_pruning.sparsegpt import SparseGPTPruning, sparsegpt_prune_
from llm_pruning.wanda import band_sparsities


def test_identity_hessian_reduces_to_per_block_magnitude_pruning():
    torch.manual_seed(0)
    weight = torch.randn(6, 10)
    pruned = weight.clone()
    removed = sparsegpt_prune_(pruned, torch.eye(10) * 3, .5, block_size=4)
    expected = weight.clone()
    for first in range(0, 10, 4):
        block = expected[:, first:first + 4]
        count = int(block.numel() * .5)
        order = torch.argsort(block.square().flatten(), stable=True)[:count]
        flat = block.reshape(-1).clone()
        flat[order] = 0
        expected[:, first:first + 4] = flat.reshape(block.shape)
    assert removed == 12 + 12 + 6
    assert torch.allclose(pruned, expected)


def test_error_propagation_beats_zeroing_the_same_mask():
    torch.manual_seed(1)
    inputs = torch.randn(256, 12) @ torch.randn(12, 12)  # correlated inputs
    weight = torch.randn(8, 12)
    pruned = weight.clone()
    sparsegpt_prune_(pruned, inputs.T @ inputs, .5, block_size=4, damping=1e-4)
    zeroed = weight.masked_fill(pruned.eq(0), 0)
    error = lambda w: float((inputs @ (weight - w).T).norm())
    assert int(pruned.eq(0).sum()) == 48
    assert error(pruned) < error(zeroed)
    unchanged = weight.clone()
    assert sparsegpt_prune_(unchanged, inputs.T @ inputs, 0) == 0 and torch.equal(unchanged, weight)
    with pytest.raises(ValueError):
        sparsegpt_prune_(weight.clone(), torch.eye(5), .5)


def _calibration():
    ids = torch.tensor([[1, 4, 9, 7, 3, 5], [1, 3, 5, 8, 2, 6]])
    mask = torch.ones_like(ids)
    mask[1, :2] = 0
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    return [{"input_ids": ids, "attention_mask": mask, "position_ids": positions}]


def test_sequential_sparsegpt_prunes_restores_and_accepts_layer_profiles(tiny_model):
    original = {name: p.detach().clone() for name, p in tiny_model.named_parameters()}
    with SparseGPTPruning(tiny_model, block_size=4) as pruning:
        values = band_sparsities(pruning.layer_sizes(), .5, (1, 2), .25)
        report = pruning.apply(_calibration(), values)
        assert report["method"] == "sparsegpt_sequential_v1" and len(report["projections"]) == 14
        for item, (index, group) in zip(report["projections"], [(i, g) for i, g in enumerate(pruning.groups) for _ in g]):
            assert item["selected_zero_elements"] > 0
            assert item["weight_elements"] - item["nonzero_elements"] >= item["selected_zero_elements"] * .9
        layer0 = sum(i["selected_zero_elements"] for i in report["projections"][:7])
        layer1 = sum(i["selected_zero_elements"] for i in report["projections"][7:])
        assert layer0 > layer1
    assert all(torch.equal(p, original[name]) for name, p in tiny_model.named_parameters())
    assert all(not module._forward_pre_hooks for module in tiny_model.modules())
    with pytest.raises(ValueError):
        with SparseGPTPruning(tiny_model) as pruning:
            pruning.apply(_calibration(), .5, protected={})


def test_failed_factorization_escalates_damping_and_records_it(monkeypatch):
    real = torch.linalg.cholesky_ex
    calls = []

    def flaky(matrix, *args, **kwargs):
        calls.append(1)
        factor, info = real(matrix, *args, **kwargs)
        return factor, torch.ones_like(info) if len(calls) == 1 else info

    monkeypatch.setattr(torch.linalg, "cholesky_ex", flaky)
    torch.manual_seed(2)
    inputs = torch.randn(64, 6)
    stats = {}
    sparsegpt_prune_(torch.randn(4, 6), inputs.T @ inputs, .5, block_size=3, damping=.01, stats=stats)
    assert stats["damping_used"] == pytest.approx(.1)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", lambda m, *a, **k: (m, torch.ones((), dtype=torch.int32)))
    with pytest.raises(ValueError, match="damping"):
        sparsegpt_prune_(torch.randn(4, 6), inputs.T @ inputs, .5, retries=1)
