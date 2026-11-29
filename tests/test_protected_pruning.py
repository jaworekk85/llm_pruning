"""Offline protected Wanda: line mapping, matched budgets, reallocation and controls."""
import pytest
import torch

from llm_pruning.components import ComponentRegistry
from llm_pruning.protected_pruning import component_weight_lines, protected_footprint, protection_conditions
from llm_pruning.wanda import ProtectedLines, WandaPruning, model_cost, protected_wanda_selection, wanda_indices


def calibration():
    ids = torch.tensor([[1, 4, 9, 7], [1, 3, 5, 8]])
    mask = torch.ones_like(ids)
    return [{"input_ids": ids, "attention_mask": mask, "position_ids": mask.cumsum(-1) - 1}]


def plain_selection(weight, norm, sparsity):
    selected = torch.zeros(weight.shape, dtype=torch.bool)
    selected.scatter_(1, wanda_indices(weight, norm, sparsity), True)
    return selected


def test_unprotected_selection_equals_row_wise_wanda_across_chunks():
    torch.manual_seed(3)
    weight, norm = torch.randn(5, 8), torch.rand(8)
    for sparsity in (0, .25, .5, 1):
        selected, reallocated = protected_wanda_selection(weight, norm, sparsity, ProtectedLines(), chunk_rows=2)
        assert reallocated == 0
        assert torch.equal(selected, plain_selection(weight, norm, sparsity))


def test_protected_row_shortfall_goes_to_lowest_remaining_scores_in_matrix():
    weight = torch.tensor([[1., 1., 1., 1.], [4., 1., 3., 2.]])
    selected, reallocated = protected_wanda_selection(weight, torch.ones(4), .25, ProtectedLines(rows=(0,)))
    assert reallocated == 1
    assert torch.equal(selected, torch.tensor([[False] * 4, [False, True, False, True]]))


def test_protected_column_is_skipped_within_each_row():
    weight = torch.tensor([[1., 5., 2., 9.], [.5, 3., 1., 4.]])
    selected, reallocated = protected_wanda_selection(weight, torch.ones(4), .5, ProtectedLines(columns=(0,)))
    assert reallocated == 0
    assert torch.equal(selected, torch.tensor([[False, True, True, False], [False, True, True, False]]))


def test_random_protection_keeps_exact_count_and_never_selects_protected():
    generator = torch.Generator().manual_seed(7)
    for _ in range(20):
        weight, norm = torch.randn(6, 10, generator=generator), torch.rand(10, generator=generator)
        lines = ProtectedLines(rows=(1, 4), columns=(0, 7))
        selected, _ = protected_wanda_selection(weight, norm, .5, lines, chunk_rows=4)
        rows, columns = lines.mask(weight.shape)
        assert int(selected.sum()) == 6 * 5
        assert not (selected & (rows[:, None] | columns[None, :])).any()


def test_protected_lines_validation_and_infeasible_budget():
    with pytest.raises(ValueError):
        ProtectedLines(rows=(-1,))
    with pytest.raises(ValueError):
        ProtectedLines(columns=(True,))
    assert ProtectedLines(rows=(2, 0, 2)).rows == (0, 2)
    assert ProtectedLines(rows=(0,), columns=(1,)).count((3, 4)) == 4 + 3 - 1
    with pytest.raises(ValueError, match="exceed"):
        ProtectedLines(rows=(3,)).count((3, 4))
    with pytest.raises(ValueError, match="too few"):
        protected_wanda_selection(torch.ones(2, 4), torch.ones(4), .5, ProtectedLines(rows=(0, 1)))
    selected, _ = protected_wanda_selection(torch.ones(2, 4), torch.ones(4), .5, ProtectedLines(rows=(0,)))
    assert selected[1].all() and not selected[0].any()


def test_component_lines_cover_heads_shared_kv_and_mlp_groups(tiny_model):
    registry = ComponentRegistry(tiny_model, mlp_group_size=6)
    lines = component_weight_lines(registry, ["layer.1.attn.head.3", "layer.1.attn.head.2", "layer.0.mlp.group.1"])
    head_rows, kv_rows, group = tuple(range(8, 16)), tuple(range(4, 8)), tuple(range(6, 12))
    assert lines["model.layers.1.self_attn.q_proj"] == ProtectedLines(rows=head_rows)
    assert lines["model.layers.1.self_attn.o_proj"] == ProtectedLines(columns=head_rows)
    assert lines["model.layers.1.self_attn.k_proj"] == ProtectedLines(rows=kv_rows)
    assert lines["model.layers.1.self_attn.v_proj"] == ProtectedLines(rows=kv_rows)
    assert lines["model.layers.0.mlp.gate_proj"] == ProtectedLines(rows=group)
    assert lines["model.layers.0.mlp.up_proj"] == ProtectedLines(rows=group)
    assert lines["model.layers.0.mlp.down_proj"] == ProtectedLines(columns=group)
    ignored = component_weight_lines(registry, ["layer.1.attn.head.3"], shared_kv="ignore")
    assert set(ignored) == {"model.layers.1.self_attn.q_proj", "model.layers.1.self_attn.o_proj"}
    footprint = protected_footprint(registry, ignored)
    assert footprint["protected_weight_elements"] == 4 * 16 + 4 * 16
    with pytest.raises(ValueError):
        component_weight_lines(registry, ["layer.1.attn.head.3"], shared_kv="maybe")


def run_wanda(model, sparsity, protected=None):
    with WandaPruning(model) as pruning:
        report = pruning.apply(calibration(), sparsity, protected=protected)
        weights = {name: module.weight.detach().clone() for group in pruning.groups for name, module in group.items()}
        cost = model_cost(model)
    return report, weights, cost


def test_empty_protection_reproduces_plain_wanda(tiny_model):
    plain_report, plain, _ = run_wanda(tiny_model, .5)
    report, protected, _ = run_wanda(tiny_model, .5, protected={})
    assert report["method"] == "wanda_sequential_protected_v1"
    assert report["protection"]["reallocated_elements"] == 0
    assert all(torch.equal(protected[name], plain[name]) for name in plain)
    assert [item["zero_pattern_sha256"] for item in report["projections"]] == [
        item["zero_pattern_sha256"] for item in plain_report["projections"]]


def test_component_protection_keeps_weights_and_matches_every_matrix_budget(tiny_model):
    original = {name: value.detach().clone() for name, value in tiny_model.named_parameters()}
    registry = ComponentRegistry(tiny_model, mlp_group_size=6)
    lines = component_weight_lines(registry, ["layer.0.attn.head.1", "layer.1.mlp.group.2"])
    _, plain, plain_cost = run_wanda(tiny_model, .5)
    report, protected, cost = run_wanda(tiny_model, .5, protected=lines)
    modules = dict(tiny_model.named_modules())
    for name, weight in protected.items():
        assert int(weight.eq(0).sum()) == int(plain[name].eq(0).sum())
        if name in lines:
            rows, columns = lines[name].mask(tuple(weight.shape))
            spared = rows[:, None] | columns[None, :]
            assert torch.equal(weight[spared], original[f"{name}.weight"][spared])
            assert not torch.equal(weight, plain[name])
        assert modules[name].weight.shape == weight.shape
    assert cost["prunable_nonzero_count"] == plain_cost["prunable_nonzero_count"]
    summary = report["protection"]
    assert summary["protected_elements"] == protected_footprint(registry, lines)["protected_weight_elements"]
    assert summary["reallocated_elements"] > 0  # q_proj and gate/up rows are fully protected
    assert all(torch.equal(value, original[name]) for name, value in tiny_model.named_parameters())
    assert all(not module._forward_pre_hooks for module in tiny_model.modules())


@pytest.mark.parametrize("protected", [
    {"model.layers.0.self_attn.nope": ProtectedLines()},
    {"model.layers.0.self_attn.q_proj": {"rows": [0]}},
    {"model.layers.0.self_attn.q_proj": ProtectedLines(rows=tuple(range(16)))},
    {"model.layers.0.self_attn.q_proj": ProtectedLines(rows=(99,))},
    [("model.layers.0.self_attn.q_proj", ProtectedLines())],
])
def test_invalid_protection_fails_before_any_mutation(tiny_model, protected):
    original = {name: value.detach().clone() for name, value in tiny_model.named_parameters()}
    with WandaPruning(tiny_model) as pruning:
        with pytest.raises(ValueError):
            pruning.apply(calibration(), .5, protected=protected)
        assert all(torch.equal(value, original[name]) for name, value in tiny_model.named_parameters())
    assert all(not module._forward_pre_hooks for module in tiny_model.modules())


def test_protection_conditions_are_disjoint_matched_and_report_footprints(tiny_model):
    registry = ComponentRegistry(tiny_model, mlp_group_size=6)
    selected = ["layer.1.attn.head.0", "layer.0.mlp.group.0"]
    result = protection_conditions(registry, selected, seed=5, repeats=2)
    conditions, footprints = result["conditions"], result["footprints"]
    assert conditions["unprotected"] == [] and conditions["selected"] == selected
    assert footprints["unprotected"]["protected_weight_elements"] == 0
    controls = [name for name in conditions if name.startswith(("random_", "layer_cost_matched_"))]
    assert len(controls) == 4
    for name in controls:
        assert not set(conditions[name]) & set(selected)
        assert footprints[name]["component_count"] == 2
    for name in controls:
        if name.startswith("layer_cost_matched_"):
            assert footprints[name]["protected_weight_elements"] == footprints["selected"]["protected_weight_elements"]
    assert protection_conditions(registry, selected, seed=5, repeats=2) == result
