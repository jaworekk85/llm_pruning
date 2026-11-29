"""Offline protection-condition loop and the validation protected composition screen."""
from dataclasses import replace
import csv
import json
from unittest.mock import patch

import pytest
import torch

from experiments.icml2027.probe_composition_components import run_probes
from experiments.icml2027.run_protected_composition_screen import load_selection, run_screen
from llm_pruning.components import ComponentRegistry
from llm_pruning.protected_pruning import component_weight_lines, run_protection_conditions
from test_composition_data import dataset_config


def calibration():
    ids = torch.tensor([[1, 4, 9, 7], [1, 3, 5, 8]])
    mask = torch.ones_like(ids)
    return [{"input_ids": ids, "attention_mask": mask, "position_ids": mask.cumsum(-1) - 1}]


def test_condition_loop_prunes_each_condition_evaluates_and_restores(tiny_model):
    registry = ComponentRegistry(tiny_model, mlp_group_size=6)
    original = {name: value.detach().clone() for name, value in tiny_model.named_parameters()}
    conditions = {"unprotected": [], "selected": ["layer.0.mlp.group.1"], "control": ["layer.0.mlp.group.2"]}
    down = dict(tiny_model.named_modules())["model.layers.0.mlp.down_proj"]
    seen = []

    def evaluate(name):
        seen.append(name)
        return {"zeros_in_group1": int(down.weight[:, 6:12].eq(0).sum())}

    results = run_protection_conditions(registry, conditions, calibration(), .5, evaluate)
    assert seen == list(conditions) and [r["condition"] for r in results] == list(conditions)
    assert results[1]["result"]["zeros_in_group1"] == 0 < results[0]["result"]["zeros_in_group1"]
    assert results[0]["protected_weight_elements"] == 0 < results[1]["protected_weight_elements"]
    assert results[1]["protected_weight_elements"] == results[2]["protected_weight_elements"]
    assert len({r["cost"]["prunable_nonzero_count"] for r in results}) == 1
    assert all(torch.equal(value, original[name]) for name, value in tiny_model.named_parameters())
    lines = component_weight_lines(registry, conditions["selected"])
    assert set(lines) == {f"model.layers.0.mlp.{p}_proj" for p in ("gate", "up", "down")}


def test_condition_loop_rejects_infeasible_protection_without_mutation(tiny_model):
    registry = ComponentRegistry(tiny_model, mlp_group_size=6)
    original = {name: value.detach().clone() for name, value in tiny_model.named_parameters()}
    everything = [f"layer.0.mlp.group.{g}" for g in range(3)]
    with pytest.raises(ValueError, match="too few"):
        run_protection_conditions(registry, {"unprotected": [], "all": everything}, calibration(), .5, lambda name: None)
    assert all(torch.equal(value, original[name]) for name, value in tiny_model.named_parameters())
    with pytest.raises(ValueError):
        run_protection_conditions(registry, {}, calibration(), .5, lambda name: None)


def make_selection(tmp_path, tiny_loaded, config):
    with patch("experiments.icml2027.probe_composition_components.load_model", return_value=tiny_loaded):
        output = run_probes(config, "probe", tmp_path / "results", granularity="mlp_group", mlp_group_size=8,
                            max_source_groups=None, top_k=1)
    return output / "selection.json"


def test_protected_screen_end_to_end_artifacts_and_restoration(tmp_path, tiny_loaded):
    config = replace(dataset_config(tmp_path), calibration_modes=("composed",), calibration_seeds=(7,))
    selection = make_selection(tmp_path, tiny_loaded, config)
    original = {name: p.clone() for name, p in tiny_loaded.model.named_parameters()}
    with patch("experiments.icml2027.run_protected_composition_screen.load_model", return_value=tiny_loaded) as loader:
        output = run_screen(config, selection, tmp_path / "results", repeats=1, strategies=("random",))
        with pytest.raises(FileExistsError):
            run_screen(config, selection, tmp_path / "results", repeats=1, strategies=("random",))
        assert loader.call_count == 1
    manifest = json.loads((output / "manifest.json").read_text())
    metrics = json.loads((output / "metrics.json").read_text())
    assert manifest["status"] == "complete" and manifest["selection"]["sha256"]
    assert [m["condition"] for m in metrics] == ["unprotected", "selected", "random_000"]
    assert "vs_unprotected" not in metrics[0] and all("vs_unprotected" in m for m in metrics[1:])
    assert len({m["cost"]["prunable_nonzero_count"] for m in metrics}) == 1
    assert metrics[1]["components"] == json.loads(selection.read_text())["components"]
    with (output / "decisions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == (1 + 3) * 2 * 5
    assert len((output / "summary.md").read_text().splitlines()) <= 40
    assert all(torch.equal(p, original[name]) for name, p in tiny_loaded.model.named_parameters())
    assert all(not m._forward_pre_hooks for m in tiny_loaded.model.modules())


def test_selection_provenance_and_split_guards_load_no_model(tmp_path, tiny_loaded):
    config = replace(dataset_config(tmp_path), calibration_modes=("composed",), calibration_seeds=(7,))
    selection = make_selection(tmp_path, tiny_loaded, config)
    with pytest.raises(ValueError, match="model"):
        load_selection(selection, replace(config, model_name="other"))
    data = json.loads(selection.read_text())
    tampered = tmp_path / "tampered"
    tampered.mkdir()
    (tampered / "manifest.json").write_text((selection.parent / "manifest.json").read_text())
    (tampered / "selection.json").write_text(json.dumps({**data, "chosen_on_split": "validation"}))
    with pytest.raises(ValueError, match="discovery"):
        load_selection(tampered / "selection.json", config)
    with patch("experiments.icml2027.run_protected_composition_screen.load_model") as loader:
        with pytest.raises(ValueError, match="validation"):
            run_screen(replace(config, split="test"), selection, tmp_path / "out")
        with pytest.raises(ValueError, match="below 1"):
            run_screen(replace(config, retained_fractions=(1.,)), selection, tmp_path / "out")
        assert loader.call_count == 0
    assert not (tmp_path / "out").exists()
