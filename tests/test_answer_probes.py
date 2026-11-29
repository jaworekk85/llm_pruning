"""Offline answer-loss probes, contrast ranking and the discovery-only composition runner."""
import json
from unittest.mock import patch

import pytest
import torch

from experiments.icml2027.probe_composition_components import discovery_records, main, run_probes
from llm_pruning.answer_probes import (AnswerExample, answer_nll, probe_answer_components,
                                       rank_component_effects, select_top_components)
from llm_pruning.component_masks import ComponentMask
from llm_pruning.components import ComponentRegistry
from llm_pruning.protected_pruning import protection_conditions
from test_composition_data import dataset_config


def examples():
    return [AnswerExample("e1", "Code of Ab is 41.\nAnswer:", " 41", "a", "g1"),
            AnswerExample("e2", "Value of 41 is 78.\nAnswer:", " 78", "b", "g1"),
            AnswerExample("e3", "Value of Ab?\nAnswer:", " 78", "composed", "g1"),
            AnswerExample("e4", "Longer prompt with more words here.\nAnswer:", " 5", "composed", "g2")]


def reference_nll(loaded, example):
    tokenizer = loaded.tokenizer
    prompt = tokenizer(example.prompt)["input_ids"]
    ids = torch.tensor([tokenizer(example.prompt + example.answer)["input_ids"]])
    with torch.no_grad():
        log_probs = torch.log_softmax(loaded.model(input_ids=ids).logits[0].double(), dim=-1)
    return -sum(log_probs[t - 1, ids[0, t]].item() for t in range(len(prompt), ids.shape[1]))


def test_answer_nll_matches_unbatched_reference_and_is_padding_invariant(tiny_loaded):
    items = examples()
    batched = answer_nll(tiny_loaded, items, add_special_tokens=True, batch_size=4)
    single = answer_nll(tiny_loaded, items, add_special_tokens=True, batch_size=1)
    assert batched == pytest.approx(single, abs=1e-4)
    assert batched == pytest.approx([reference_nll(tiny_loaded, e) for e in items], abs=1e-4)
    assert all(value > 0 for value in batched)


def test_component_probe_equals_separate_masked_measurements(tiny_loaded):
    registry = ComponentRegistry(tiny_loaded.model, mlp_group_size=8)
    components = ["layer.0.attn.head.1", "layer.0.mlp.group.2"]
    baseline, deltas = probe_answer_components(tiny_loaded, registry, examples(), components,
                                               add_special_tokens=True, batch_size=2)
    assert list(deltas) == components
    for component in components:
        with ComponentMask(registry, [component]):
            masked = answer_nll(tiny_loaded, examples(), add_special_tokens=True)
        assert deltas[component] == pytest.approx([m - b for m, b in zip(masked, baseline)], abs=1e-6)
    assert all(not module._forward_pre_hooks for module in tiny_loaded.model.modules())
    assert answer_nll(tiny_loaded, examples(), add_special_tokens=True) == pytest.approx(baseline, abs=1e-6)
    with pytest.raises(ValueError):
        probe_answer_components(tiny_loaded, registry, examples(), components * 2, add_special_tokens=True)


def test_ranking_averages_clusters_equally_and_contrasts_worst_reference():
    items = examples() + [AnswerExample("e5", "Extra composed in g2.\nAnswer:", " 6", "composed", "g2")]
    deltas = {"x": [1., 0., 2., 4., 6.],   # composed: mean(g1=2, g2=5) = 3.5; worst ref 1 -> 2.5
              "y": [0., 3., 3., 3., 3.],   # composed 3, worst ref 3 -> 0
              "z": [0., 0., 2.5, 2.5, 2.5]}  # composed 2.5, refs 0 -> 2.5 (tie with x, keeps order)
    ranking = rank_component_effects(items, deltas, target_labels=("composed",), reference_labels=("a", "b"))
    assert [row["component"] for row in ranking] == ["x", "z", "y"]
    assert ranking[0]["score"] == pytest.approx(2.5) and ranking[0]["label_clusters"]["composed"] == 2
    mean = rank_component_effects(items, deltas, target_labels=("composed",), reference_labels=("a", "b"),
                                  reference_aggregate="mean")
    assert {row["component"]: row["score"] for row in mean}["y"] == pytest.approx(1.5)
    assert rank_component_effects(items, deltas, target_labels=("composed",))[0]["component"] == "x"
    assert select_top_components(ranking, 2) == ["x", "z"]
    assert select_top_components(ranking, 5, positive_only=True) == ["x", "z"]
    for bad in ({"target_labels": ()}, {"target_labels": ("a",), "reference_labels": ("a",)},
                {"target_labels": ("missing",)}, {"target_labels": ("composed",), "reference_aggregate": "min"}):
        with pytest.raises(ValueError):
            rank_component_effects(items, deltas, **bad)
    with pytest.raises(ValueError):
        rank_component_effects(items, {"x": [1.]}, target_labels=("composed",))


def test_examples_validation():
    with pytest.raises(ValueError):
        AnswerExample("e", "prompt", "", "a", "g")
    with pytest.raises(ValueError):
        rank_component_effects([examples()[0], examples()[0]], {"x": [0., 0.]}, target_labels=("a",))


def test_discovery_records_use_only_discovery_reference_groups(tmp_path):
    config = dataset_config(tmp_path)
    records, groups = discovery_records(config, labels=("composed", "a", "b"), max_source_groups=1)
    assert len(groups) == 1 and {r.split for r in records} == {"discovery"}
    assert {r.metadata["variant"] for r in records} == {"composed", "a", "b"}
    with pytest.raises(ValueError):
        discovery_records(config, labels=("composed", "staged"), max_source_groups=None)


def test_runner_writes_selection_usable_for_protection(tmp_path, tiny_loaded):
    config = dataset_config(tmp_path)
    with patch("experiments.icml2027.probe_composition_components.load_model", return_value=tiny_loaded) as loader:
        output = run_probes(config, "probe", tmp_path / "results", granularity="both", mlp_group_size=8,
                            max_source_groups=None, top_k=2)
        with pytest.raises(FileExistsError):
            run_probes(config, "probe", tmp_path / "results")
        assert loader.call_count == 1
    manifest = json.loads((output / "manifest.json").read_text())
    selection = json.loads((output / "selection.json").read_text())
    ranking = json.loads((output / "ranking.json").read_text())
    assert manifest["status"] == "complete" and manifest["selection_split"] == "discovery"
    assert selection["chosen_on_split"] == "discovery" and len(selection["components"]) == 2
    registry = ComponentRegistry(tiny_loaded.model, mlp_group_size=8)
    assert len(ranking) == len(registry.components)
    assert len((output / "summary.md").read_text().splitlines()) <= 40
    conditions = protection_conditions(registry, selection["components"], repeats=1, strategies=("random",))
    assert conditions["conditions"]["selected"] == selection["components"]
    assert all(not module._forward_pre_hooks for module in tiny_loaded.model.modules())


def test_unpinned_research_and_validate_only_load_no_model(tmp_path, monkeypatch, capsys):
    config = dataset_config(tmp_path, fixture=False)
    with patch("experiments.icml2027.probe_composition_components.load_model") as loader:
        with pytest.raises(ValueError):
            run_probes(config, "probe", tmp_path / "results")
        path = tmp_path / "config.json"
        data = {**config.to_dict(), "dataset_path": str(config.dataset_path)}
        data["retained_fractions"] = list(data["retained_fractions"])
        path.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["probe", "--config", str(path), "--experiment-name", "x", "--validate-only"])
        main()
        assert loader.call_count == 0
    assert "no model loaded" in capsys.readouterr().out
    assert not (tmp_path / "results").exists()
