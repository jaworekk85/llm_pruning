"""Wanda, magnitude pruning and RTN on the language decoder or vision tower of a tiny VLM."""
import pytest
import torch

from llm_pruning.scenes import Scene, SceneObject, render_scene
from llm_pruning.vision_language import format_vision_prompt
from llm_pruning.wanda import WandaPruning, decoder_stack, model_cost, projection_layers
from llm_pruning.weight_compression import MagnitudePruning, RoundToNearest, quantize_rtn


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
    assert analysis["compression"]["wanda_retained0.5"]["prunable_nonzero_fraction"] <= 0.51
    assert len((output / "summary.md").read_text(encoding="utf-8").splitlines()) <= 40
    for bad in (dict(split="test"), dict(split="discovery"), dict(retained_fractions=(0.5,)), dict(retained_fractions=(1.0, 1.2))):
        with pytest.raises(ValueError):
            BindingScreenConfig("x", str(path), "m", **bad)


def _linear_weights(model, prefix):
    return {n: m.weight.clone() for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.startswith(prefix)}


def test_wanda_prunes_vision_tower_only_and_restores(tiny_vlm):
    model = tiny_vlm.model
    stack = decoder_stack(model, "vision")
    groups = projection_layers(model, "vision")
    assert stack.packed and stack.prefix == "model.visual.blocks" and len(groups) == model.config.vision_config.depth
    assert set(groups[0]) == {f"model.visual.blocks.0.{n}" for n in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")}
    batch = _batch(tiny_vlm, ["red", "green"])
    language = _linear_weights(model, "model.language_model")
    merger = _linear_weights(model, "model.visual.merger")
    vision = _linear_weights(model, "model.visual.blocks")
    with WandaPruning(model, "vision") as pruning:
        report = pruning.apply([batch], 0.5)
        assert report["part"] == "vision" and len(report["projections"]) == 4 * len(groups)
        for group in groups:
            for module in group.values():
                assert ((module.weight == 0).sum(dim=1) >= module.in_features // 2).all()
        assert all(torch.equal(w, _linear_weights(model, "model.language_model")[n]) for n, w in language.items())
        assert all(torch.equal(w, _linear_weights(model, "model.visual.merger")[n]) for n, w in merger.items())
    assert all(torch.equal(w, _linear_weights(model, "model.visual.blocks")[n]) for n, w in vision.items())
    with pytest.raises(ValueError):
        decoder_stack(model, "audio")


@pytest.mark.parametrize("part", ["language", "vision"])
def test_magnitude_and_rtn_are_reversible_and_scoped(tiny_vlm, part):
    model = tiny_vlm.model
    groups = projection_layers(model, part)
    before = _linear_weights(model, "")
    with MagnitudePruning(model, part) as pruning:
        report = pruning.apply(0.5)
        assert report["part"] == part and len(report["projections"]) == sum(len(g) for g in groups)
        for group in groups:
            for name, module in group.items():
                w, kept = module.weight, before[name].abs()
                assert ((w == 0).sum(dim=1) >= module.in_features // 2).all()
                # Survivors are at least as large as anything removed in the same row.
                removed = kept.masked_fill(w != 0, -1).amax(dim=1)
                assert (kept.masked_fill(w == 0, float("inf")).amin(dim=1) >= removed).all()
    assert all(torch.equal(m.weight, before[n]) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear))
    with RoundToNearest(model, part) as quant:
        report = quant.apply(3, group_size=16)
        assert all(0 < p["relative_frobenius_error"] < 1 for p in report["projections"])
        module = next(iter(groups[0].values()))
        assert module.weight[0, :16].unique().numel() <= 2 ** 3
        others = [n for n in before if not n.startswith(next(iter(groups[0])).rsplit(".", 3)[0].rsplit(".", 1)[0])]
        assert all(torch.equal(dict(model.named_modules())[n].weight, before[n]) for n in others)
    assert all(torch.equal(m.weight, before[n]) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear))
    with pytest.raises(ValueError):
        with RoundToNearest(model, part) as quant:
            quant.apply(4, group_size=7)


def test_quantize_rtn_reconstructs_group_extremes():
    weight = torch.tensor([[0.0, 1.0, 2.0, 3.0], [-2.0, 0.0, 2.0, 4.0]])
    assert torch.equal(quantize_rtn(weight, 2, 4), weight)  # grid-aligned groups are exact
    # The zero point is rounded (as in GPTQ/AWQ RTN), so an off-grid minimum moves.
    assert torch.equal(quantize_rtn(torch.tensor([[-1.0, -1.0, 5.0, 5.0]]), 2, 4), torch.tensor([[0.0, 0.0, 4.0, 4.0]]))
    out = quantize_rtn(torch.randn(8, 32), 4, 8)
    assert out.shape == (8, 32)
    for bad in (dict(bits=1, group_size=4), dict(bits=4, group_size=3)):
        with pytest.raises(ValueError):
            quantize_rtn(weight, **bad)


def test_binding_screen_runs_mixed_compressions(tmp_path, tiny_vlm):
    import csv
    import json
    from unittest.mock import patch

    from experiments.iccv2027.build_binding_scenes import build_dataset
    from experiments.iccv2027.run_binding_screen import BindingScreenConfig, run_screen

    path = build_dataset(tmp_path / "data", groups_per_split=3, version="binding_scenes_v3")
    specs = [{"method": "magnitude", "level": 0.5, "scope": "language"}, {"method": "rtn", "level": 3, "scope": "language"},
             {"method": "wanda", "level": 0.5, "scope": "vision"}, {"method": "rtn", "level": 4, "scope": "vision"},
             {"method": "awq", "level": 3, "scope": "language"}]
    config = BindingScreenConfig("mixed", str(path), "offline-random", max_groups=3, compressions=specs,
                                 rtn_group_size=16, calibration_groups=1, batch_size=4, max_new_tokens=2,
                                 n_bins=2, bootstrap_samples=10, fixture_run=True)
    dense = _linear_weights(tiny_vlm.model, "")
    with patch("experiments.iccv2027.run_binding_screen.load_vision_model", return_value=tiny_vlm):
        output = run_screen(config, tmp_path / "results")
    assert all(torch.equal(m.weight, dense[n]) for n, m in tiny_vlm.model.named_modules() if isinstance(m, torch.nn.Linear))
    with (output / "decisions.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected = {"dense", "magnitude_retained0.5", "rtn_w3", "wanda_retained0.5_vision", "rtn_w4_vision", "awq_w3"}
    assert {r["condition"] for r in rows} == expected and len(rows) == 6 * 3 * 8
    analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    assert set(analysis["contrasts"]) == expected - {"dense"}
    assert analysis["compression"]["rtn_w3"]["mean_relative_weight_error"] > 0
    assert analysis["compression"]["awq_w3"]["mean_error_ratio_vs_rtn"] <= 1 + 1e-9
    assert analysis["compression"]["wanda_retained0.5_vision"]["scope"] == "vision"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"]["layout"] == "shared"
    for bad in (dict(compressions=[{"method": "rtn", "level": 0.5, "scope": "language"}]),
                dict(compressions=[{"method": "wanda", "level": 0.5, "scope": "audio"}]),
                dict(compressions=specs[:1] * 2), dict(compressions=specs, retained_fractions=(1.0, 0.5))):
        with pytest.raises(ValueError):
            BindingScreenConfig("x", str(path), "m", **bad)


@pytest.mark.parametrize("part", ["language", "vision"])
def test_awq_never_worse_than_rtn_on_calibration_and_restores(tiny_vlm, part):
    from llm_pruning.weight_compression import ActivationAwareQuantization, awq_search

    model = tiny_vlm.model
    batch = _batch(tiny_vlm, ["red", "blue"])
    before = _linear_weights(model, "")
    with ActivationAwareQuantization(model, part) as awq:
        report = awq.apply([batch], 3, group_size=16, grid=5, max_rows=64)
        assert report["part"] == part and len(report["projections"]) == sum(len(g) for g in projection_layers(model, part))
        assert all(p["output_error"] <= p["rtn_output_error"] + 1e-9 for p in report["projections"])
        assert all(0 <= p["alpha"] < 1 and 0 < p["calibration_rows"] <= 64 for p in report["projections"])
        changed = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not torch.equal(m.weight, before[n])]
        prefix = decoder_stack(model, part).prefix
        assert changed and all(n.startswith(prefix) for n in changed)
    assert all(torch.equal(m.weight, before[n]) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear))
    # Alpha 0 reproduces RTN exactly; a dominant input channel makes scaling pay off.
    weight = torch.randn(8, 16)
    inputs = torch.randn(256, 16)
    inputs[:, 3] *= 50
    _, alpha, error, rtn_error = awq_search(weight, inputs, inputs.abs().mean(dim=0), 3, 16, grid=10)
    assert error <= rtn_error and alpha > 0
    with pytest.raises(ValueError):
        with ActivationAwareQuantization(model, part) as awq:
            awq.apply([batch], 3, group_size=7)


def test_matched_noise_copies_rtn_error_norms_with_random_direction(tiny_vlm):
    from llm_pruning.weight_compression import MatchedNoise, matched_noise

    weight = torch.randn(4, 32)
    gen = lambda seed: torch.Generator().manual_seed(seed)
    noisy = matched_noise(weight, 3, 16, gen(0))
    rtn_error = (quantize_rtn(weight, 3, 16) - weight).reshape(4, 2, 16).norm(dim=-1)
    assert (noisy - weight).reshape(4, 2, 16).norm(dim=-1) == pytest.approx(rtn_error, rel=1e-4)
    assert torch.equal(noisy, matched_noise(weight, 3, 16, gen(0)))
    assert not torch.allclose(noisy, matched_noise(weight, 3, 16, gen(1)))
    assert not torch.allclose(noisy, quantize_rtn(weight, 3, 16))
    model = tiny_vlm.model
    before = _linear_weights(model, "")
    with MatchedNoise(model, "language") as noise:
        report = noise.apply(3, group_size=16, seed=2)
        assert report["seed"] == 2 and all(p["relative_frobenius_error"] > 0 for p in report["projections"])
    assert all(torch.equal(m.weight, before[n]) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear))


def test_noise_specs_need_seeds_and_get_distinct_names(tmp_path):
    from experiments.iccv2027.build_binding_scenes import build_dataset
    from experiments.iccv2027.run_binding_screen import BindingScreenConfig, condition_name

    path = build_dataset(tmp_path / "data", groups_per_split=1)
    specs = [{"method": "noise", "level": 3, "scope": "language", "seed": s} for s in (0, 1)]
    config = BindingScreenConfig("n", str(path), "m", compressions=specs)
    assert [condition_name(s) for s in config.compressions] == ["noise_w3_s0", "noise_w3_s1"]
    for bad in ([{"method": "noise", "level": 3, "scope": "language"}],
                [{"method": "rtn", "level": 3, "scope": "language", "seed": 0}],
                [{"method": "noise", "level": 3, "scope": "language", "seed": "a"}]):
        with pytest.raises(ValueError):
            BindingScreenConfig("x", str(path), "m", compressions=bad)
