"""Synthetic scenes, vision-language scoring and the binding benchmark/runner (tiny models only)."""
import csv
import json
import random
from unittest.mock import patch

import pytest
import torch

from experiments.iccv2027.binding_scenes import (VARIANTS, build_records, closed_set, gold_answer, parse_answer,
                                                 validate_records)
from experiments.iccv2027.build_binding_scenes import build_dataset
from experiments.iccv2027.run_binding_baseline import BindingBaselineConfig, run_baseline, select_records
from llm_pruning.scenes import COLORS, SHAPES, Scene, SceneObject, render_scene, sample_positions
from llm_pruning.vision_language import (format_vision_prompt, generate_vision_answers, score_vision_answers,
                                         vision_answer_margins)


def test_scene_rendering_is_deterministic_and_colours_objects():
    rng = random.Random(4)
    positions = sample_positions(rng, len(SHAPES), width=336, height=336, size=72)
    colors = list(COLORS)
    scene = Scene(336, 336, tuple(SceneObject(s, colors[i], x, y, 72) for i, (s, (x, y)) in enumerate(zip(SHAPES, positions))))
    image = render_scene(scene)
    assert image.tobytes() == render_scene(Scene.from_dict(scene.to_dict())).tobytes()
    for obj in scene.objects:
        assert image.getpixel((obj.x, obj.y + 4)) == COLORS[obj.color]
    assert scene.fingerprint() == Scene.from_dict(scene.to_dict()).fingerprint() != scene.subset([0]).fingerprint()
    with pytest.raises(ValueError):
        Scene(100, 100, (SceneObject("circle", "red", 20, 20, 30), SceneObject("star", "blue", 30, 30, 30)))
    with pytest.raises(ValueError):
        Scene(100, 100, (SceneObject("circle", "red", 5, 50, 30),))
    with pytest.raises(ValueError):
        SceneObject("hexagon", "red", 50, 50, 10)


def test_binding_records_follow_from_scenes_and_stay_in_split():
    records = build_records(groups_per_split=6, seed=1)
    assert validate_records(records) == 18 and len(records) == 18 * len(VARIANTS)
    assert {r["n_objects"] for r in records} == {2, 3, 4}
    lure = next(r for r in records if r["variant"] == "conjunction_lure")
    scene = Scene.from_dict(lure["scene"])
    assert lure["probe"]["color"] in {o.color for o in scene.objects}  # feature present, conjunction absent
    assert lure["probe"]["shape"] in {o.shape for o in scene.objects} and lure["answer"] == "no"
    for tamper in ({"answer": "yes"}, {"split": "validation"}):
        bad = [dict(r) for r in records]
        bad[bad.index(next(r for r in bad if r["variant"] == "conjunction_lure"))].update(tamper)
        with pytest.raises(ValueError):
            validate_records(bad)
    with pytest.raises(ValueError):
        validate_records([r for r in records if r["variant"] != "color_absent"])
    assert gold_answer(scene, {"shape": lure["probe"]["shape"]}, "color") == lure["target"]["color"]
    assert records == build_records(groups_per_split=6, seed=1)


def test_parsing_and_closed_sets():
    assert parse_answer(" Yes.", "yes_no") == "yes" and parse_answer("Red, it is", "color") == "red"
    assert parse_answer("maybe", "yes_no") is None and parse_answer("", "color") is None
    gold, alts = closed_set({"answer": "blue", "answer_type": "color"})
    assert gold == "Blue" and "Blue" not in alts and len(alts) == len(COLORS) - 1
    assert closed_set({"answer": "no", "answer_type": "yes_no"}) == ("No", ["Yes"])


def test_vision_scores_are_batch_invariant_and_margins_consistent(tiny_vlm):
    image = render_scene(Scene(112, 112, (SceneObject("circle", "red", 40, 40, 30),)))
    other = render_scene(Scene(112, 112, (SceneObject("square", "blue", 60, 60, 30),)))
    questions = ["What color?", "Is there a square? Answer with yes or no."]
    assert format_vision_prompt(tiny_vlm.processor, questions[0]).endswith("assistant: ")
    together = score_vision_answers(tiny_vlm, [image, other], questions, ["Red", "No"], batch_size=2)
    alone = [score_vision_answers(tiny_vlm, [i], [q], [a])[0] for i, q, a in zip([image, other], questions, ["Red", "No"])]
    assert together == pytest.approx(alone, abs=1e-4) and all(s < 0 for s in together)
    margins = vision_answer_margins(tiny_vlm, [image], [questions[0]], ["Red"], [["Blue", "Green"]])
    alts = score_vision_answers(tiny_vlm, [image, image], [questions[0]] * 2, ["Blue", "Green"])
    assert margins[0]["margin"] == pytest.approx(together[0] - max(alts), abs=1e-4)
    answers = generate_vision_answers(tiny_vlm, [image, other], questions, batch_size=2, max_new_tokens=2)
    assert len(answers) == 2 and all(isinstance(a, str) for a in answers)
    for bad in (dict(golds=["Red"], alternatives=[["Red"]]), dict(golds=["Red"], alternatives=[[]])):
        with pytest.raises(ValueError):
            vision_answer_margins(tiny_vlm, [image], [questions[0]], **bad)
    with pytest.raises(ValueError):
        score_vision_answers(tiny_vlm, [image], questions, ["Red", "No"])


def test_binding_dataset_and_dense_runner(tmp_path, tiny_vlm):
    path = build_dataset(tmp_path / "data", groups_per_split=3, preview=1)
    assert (path.parent / "preview").is_dir()
    with pytest.raises(FileExistsError):
        build_dataset(tmp_path / "data", groups_per_split=3)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"name": "tiny", "dataset_path": str(path), "model_name": "offline-random",
                                       "max_groups": 2, "batch_size": 4, "max_new_tokens": 2,
                                       "fixture_run": True}), encoding="utf-8")
    config = BindingBaselineConfig.load(config_path)
    assert len(select_records(config)) == 2 * len(VARIANTS)
    with patch("experiments.iccv2027.run_binding_baseline.load_vision_model", return_value=tiny_vlm):
        output = run_baseline(config, tmp_path / "results")
        with pytest.raises(FileExistsError):
            run_baseline(config, tmp_path / "results")
    with (output / "decisions.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 16 and all(r["margin"] not in ("", None) for r in rows)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["dataset"]["benchmark_version"] == "binding_scenes_v2"
    assert len((output / "summary.md").read_text(encoding="utf-8").splitlines()) <= 40
    with pytest.raises(ValueError):
        BindingBaselineConfig("x", str(path), "m", split="test")
    with pytest.raises(ValueError):
        run_baseline(BindingBaselineConfig("y", str(path), "real/model"), tmp_path / "results")  # unpinned


def test_benchmark_versions_fix_their_shape_sets():
    from experiments.iccv2027.binding_scenes import SHAPE_SETS
    for version, shapes in SHAPE_SETS.items():
        records = build_records(groups_per_split=9, seed=3, version=version)
        used = {o["shape"] for r in records for o in r["scene"]["objects"]} | {r["probe"].get("shape") for r in records}
        assert used - {None} <= set(shapes)
    assert "diamond" not in SHAPE_SETS["binding_scenes_v2"] and "cross" not in SHAPE_SETS["binding_scenes_v1"]
    with pytest.raises(ValueError):
        build_records(groups_per_split=1, version="binding_scenes_v0")


def test_shared_layout_needs_binding_for_colour_query():
    records = build_records(groups_per_split=12, seed=5, version="binding_scenes_v3")
    groups = {}
    for r in records:
        groups.setdefault(r["source_group_id"], {})[r["variant"]] = r
    assert {g["shape_present"]["n_objects"] for g in groups.values()} == {4, 6, 8}
    for g in groups.values():
        scene = Scene.from_dict(g["shape_present"]["scene"])
        target = g["shape_present"]["target"]
        shapes = [o.shape for o in scene.objects]
        colours = [o.color for o in scene.objects]
        assert shapes.count(target["shape"]) == 1 and colours.count(target["color"]) >= 2
        assert g["conjunction_lure"]["probe"]["color"] != target["color"] and g["conjunction_lure"]["answer"] == "no"
    assert len({len(set(o["shape"] for o in g["shape_present"]["scene"]["objects"])) for g in groups.values()}) > 1


def test_next_token_logprobs_match_teacher_forced_scores(tiny_vlm):
    from llm_pruning.vision_language import next_token_logprobs

    images = [render_scene(Scene(112, 112, (SceneObject("circle", c, 40, 40, 30),))) for c in ("red", "blue", "green")]
    questions = ["Is it red?", "Does the caption 'a small blue circle on grey' fit? Answer yes or no.", "Hm?"]
    together = next_token_logprobs(tiny_vlm, images, questions, ["Y", "N"], batch_size=3)
    alone = [next_token_logprobs(tiny_vlm, [i], [q], ["Y", "N"])[0] for i, q in zip(images, questions)]
    for t, a in zip(together, alone):
        assert t == pytest.approx(a, abs=1e-4)
    forced = score_vision_answers(tiny_vlm, images, questions, ["N"] * 3, batch_size=3)
    assert [t["N"] for t in together] == pytest.approx(forced, abs=1e-4)
    for bad in (["Y", "Y"], ["Yes"], []):
        with pytest.raises(ValueError):
            next_token_logprobs(tiny_vlm, images[:1], questions[:1], bad)
