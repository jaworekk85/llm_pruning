"""Wanda on the language decoder of a vision-language model, calibrated with images."""
import pytest
import torch

from llm_pruning.scenes import Scene, SceneObject, render_scene
from llm_pruning.vision_language import format_vision_prompt
from llm_pruning.wanda import WandaPruning, decoder_stack, model_cost, projection_layers


def _batch(loaded, colors):
    images = [render_scene(Scene(112, 112, (SceneObject("circle", c, 50, 50, 40),))) for c in colors]
    texts = [format_vision_prompt(loaded.processor, "What color is the circle?") for _ in colors]
    loaded.tokenizer.padding_side = "right"
    return dict(loaded.processor(text=texts, images=images, padding=True, return_tensors="pt"))


def test_wanda_prunes_vision_language_decoder_and_restores(tiny_vlm):
    model = tiny_vlm.model
    stack = decoder_stack(model)
    groups = projection_layers(model)
    assert stack.prefix == "model.language_model.layers" and len(groups) == model.config.text_config.num_hidden_layers
    assert all(name.startswith("model.language_model.layers.") for group in groups for name in group)
    batch = _batch(tiny_vlm, ["red", "blue"])
    vision_before = {k: v.clone() for k, v in model.model.visual.state_dict().items()}
    dense = {name: module.weight.clone() for group in groups for name, module in group.items()}
    with torch.no_grad():
        dense_logits = model(**batch, use_cache=False).logits
    with WandaPruning(model) as pruning:
        report = pruning.apply([batch], 0.5)
        assert len(report["projections"]) == 7 * len(groups)
        for group in groups:
            for module in group.values():
                zeros_per_row = (module.weight == 0).sum(dim=1)
                assert (zeros_per_row >= module.in_features // 2).all()
        cost = model_cost(model)
        assert cost["prunable_nonzero_count"] <= cost["prunable_parameter_count"] // 2 + 1
        with torch.no_grad():
            assert not torch.allclose(model(**batch, use_cache=False).logits, dense_logits)
        assert all(torch.equal(v, model.model.visual.state_dict()[k]) for k, v in vision_before.items())
    assert all(torch.equal(module.weight, dense[name]) for group in groups for name, module in group.items())
    with pytest.raises(ValueError, match="input_ids and attention_mask"):
        with WandaPruning(model) as pruning:
            pruning.apply([{**batch, "labels": batch["input_ids"]}], 0.5)


def test_binding_screen_end_to_end(tmp_path, tiny_vlm):
    import csv
    import json
    from unittest.mock import patch

    from experiments.iccv2027.build_binding_scenes import build_dataset
    from experiments.iccv2027.run_binding_screen import BindingScreenConfig, run_screen

    path = build_dataset(tmp_path / "data", groups_per_split=3)
    config = BindingScreenConfig("screen", str(path), "offline-random", max_groups=3, retained_fractions=(1.0, 0.5),
                                 calibration_groups=1, calibration_batch_size=4, batch_size=4, max_new_tokens=2,
                                 n_bins=2, bootstrap_samples=10, fixture_run=True)
    dense = {n: m.weight.clone() for n, m in tiny_vlm.model.named_modules() if isinstance(m, torch.nn.Linear)}
    with patch("experiments.iccv2027.run_binding_screen.load_vision_model", return_value=tiny_vlm):
        output = run_screen(config, tmp_path / "results")
    assert all(torch.equal(m.weight, dense[n]) for n, m in tiny_vlm.model.named_modules() if isinstance(m, torch.nn.Linear))
    with (output / "decisions.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["condition"] for r in rows} == {"dense", "wanda_retained0.5"} and len(rows) == 2 * 3 * 8
    assert {r["source_group_id"].split(".")[0] for r in rows} == {"validation"}
    analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    contrast = analysis["contrasts"]["wanda_retained0.5"]
    assert set(contrast) >= {"binding_vs_constituent", "scene_vs_isolated_query", "damage_by_variant"}
    assert analysis["pruning"]["wanda_retained0.5"]["prunable_nonzero_fraction"] <= 0.51
    assert len((output / "summary.md").read_text(encoding="utf-8").splitlines()) <= 40
    for bad in (dict(split="test"), dict(split="discovery"), dict(retained_fractions=(0.5,)), dict(retained_fractions=(1.0, 1.2))):
        with pytest.raises(ValueError):
            BindingScreenConfig("x", str(path), "m", **bad)
