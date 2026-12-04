"""POPE/GQA and caption-pair loaders and their compression runners (tiny model, local parquet)."""
import io
import json
from unittest.mock import patch

import pytest
import torch

from experiments.iccv2027.standard_vqa import first_yes_no, load_gqa, load_pope, normalize, score


def _png(color):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (640, 320), color).save(buffer, format="PNG")
    return {"bytes": buffer.getvalue(), "path": None}


def _write(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pope = [{"id": str(i), "question_id": str(i), "question": "Is there a dog in the image?",
             "answer": "yes" if i % 2 else "no", "image_source": "x", "image": _png("red"), "category": "adversarial"}
            for i in range(6)]
    pq.write_table(pa.Table.from_pylist(pope), tmp_path / "pope.parquet")
    instructions = [{"id": f"q{i}", "imageId": f"im{i % 2}", "question": "What color is it?", "answer": "red",
                     "fullAnswer": "It is red."} for i in range(4)]
    pq.write_table(pa.Table.from_pylist(instructions), tmp_path / "gqa_i.parquet")
    pq.write_table(pa.Table.from_pylist([{"id": f"im{i}", "image": _png("blue")} for i in range(3)]),
                   tmp_path / "gqa_m.parquet")
    return {"pope": str(tmp_path / "pope.parquet"), "gqa_instructions": str(tmp_path / "gqa_i.parquet"),
            "gqa_images": str(tmp_path / "gqa_m.parquet")}


def test_normalization_parsing_and_loaders(tmp_path):
    assert normalize("The Black-and-white cat.") == "black and white cat"
    assert first_yes_no(" Yes, there is.") == "yes" and first_yes_no("Maybe") is None
    files = _write(tmp_path)
    pope = load_pope(files["pope"], 4, seed=1, max_side=100)
    assert len(pope) == 4 and max(pope[0]["image"].size) == 100 and pope[0]["question"].endswith("yes or no.")
    assert [i["id"] for i in pope] == [i["id"] for i in load_pope(files["pope"], 4, seed=1, max_side=100)]
    gqa = load_gqa(files["gqa_instructions"], files["gqa_images"], 3, seed=1)
    assert {i["answer"] for i in gqa} == {"red"}
    assert score(gqa[0], "Red.") == ("red", 1) and score(pope[0], "Absolutely")[1] == 0
    with pytest.raises(ValueError):
        load_pope(files["pope"], 7)


def test_standard_vqa_runner_matches_binding_conditions(tmp_path, tiny_vlm):
    import csv

    from experiments.iccv2027.build_binding_scenes import build_dataset
    from experiments.iccv2027.run_standard_vqa_screen import StandardVqaConfig, run

    binding = build_dataset(tmp_path / "binding", groups_per_split=2)
    specs = [{"method": "wanda", "level": 0.5, "scope": "language"}, {"method": "rtn", "level": 3, "scope": "language"}]
    config = StandardVqaConfig("vqa", str(binding), "offline-random", compressions=specs, pope_items=4, gqa_items=2,
                               max_side=56, calibration_groups=1, rtn_group_size=16, batch_size=4, max_new_tokens=2,
                               fixture_run=True, data_files=_write(tmp_path))
    dense = {n: m.weight.clone() for n, m in tiny_vlm.model.named_modules() if isinstance(m, torch.nn.Linear)}
    with patch("experiments.iccv2027.run_standard_vqa_screen.load_vision_model", return_value=tiny_vlm):
        output = run(config, tmp_path / "results")
    assert all(torch.equal(m.weight, dense[n]) for n, m in tiny_vlm.model.named_modules() if isinstance(m, torch.nn.Linear))
    with (output / "decisions.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["condition"] for r in rows} == {"dense", "wanda_retained0.5", "rtn_w3"} and len(rows) == 3 * 6
    analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    assert set(analysis["by_condition"]["dense"]) == {"pope", "gqa"}
    assert "d_prime" in analysis["by_condition"]["rtn_w3"]["pope"]
    with pytest.raises(ValueError):
        StandardVqaConfig("x", str(binding), "m", compressions=[{"method": "rtn", "level": 9, "scope": "language"}])


def test_caption_binding_loader_and_runner(tmp_path, tiny_vlm):
    import csv

    import pyarrow as pa
    import pyarrow.parquet as pq

    from experiments.iccv2027.build_binding_scenes import build_dataset
    from experiments.iccv2027.caption_binding import load_caption_pairs, questions
    from experiments.iccv2027.run_caption_binding_screen import CaptionBindingConfig, run

    def write(name, rows):
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / name)
        return str(tmp_path / name)

    swap = write("swap.parquet", [{"image": _png("red"), "tested_labels": [f"a red dog and a blue cat {i}",
                                                                             f"a blue dog and a red cat {i}"],
                                   "true_label": i} for i in range(5)])
    replace = write("replace.parquet", [{"image": _png("green"), "tested_labels": [f"a green box {i}", f"a pink box {i}"],
                                         "true_label": i} for i in range(4)])
    items = load_caption_pairs(swap, source="swap", family="binding", fmt="sugarcrepe", n=3, seed=1, max_side=64)
    assert len(items) == 3 and items[0]["true"].startswith("a red dog") and max(items[0]["image"].size) == 64
    assert [r for r, _ in questions(items[0])] == ["true", "negative"] and "a blue dog" in questions(items[0])[1][1]
    binding = build_dataset(tmp_path / "binding", groups_per_split=2)
    sources = [{"source": "swap", "family": "binding", "format": "sugarcrepe", "n": 4, "path": swap},
               {"source": "replace", "family": "control", "format": "sugarcrepe", "n": 3, "path": replace}]
    specs = [{"method": "wanda", "level": 0.5, "scope": "language"}, {"method": "rtn", "level": 3, "scope": "vision"}]
    config = CaptionBindingConfig("captions", str(binding), "offline-random", sources=sources, compressions=specs,
                                  max_side=56, calibration_groups=1, rtn_group_size=16, batch_size=4,
                                  bootstrap_samples=20, fixture_run=True, candidates=("Y", "N"))
    dense = {n: m.weight.clone() for n, m in tiny_vlm.model.named_modules() if isinstance(m, torch.nn.Linear)}
    with patch("experiments.iccv2027.run_caption_binding_screen.load_vision_model", return_value=tiny_vlm):
        output = run(config, tmp_path / "results")
    assert all(torch.equal(m.weight, dense[n]) for n, m in tiny_vlm.model.named_modules() if isinstance(m, torch.nn.Linear))
    with (output / "decisions.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3 * (4 + 3) * 2 and {r["condition"] for r in rows} == {"dense", "wanda_retained0.5", "rtn_w3_vision"}
    analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    entry = analysis["conditions"]["wanda_retained0.5"]
    assert set(entry) >= {"binding", "control", "binding_minus_control_d_prime_change"}
    assert 0 <= entry["binding"]["dense"]["pairwise_accuracy"] <= 1
    assert len((output / "summary.md").read_text(encoding="utf-8").splitlines()) <= 40
    from experiments.iccv2027.analyse_caption_text_prior import run as text_prior

    prior = text_prior(output, tmp_path / "results", loader=lambda *a, **k: tiny_vlm)
    counts = json.loads((prior / "analysis.json").read_text(encoding="utf-8"))["counts"]
    assert counts["swap"]["items"] == 4 and 0 <= counts["swap"]["prior_neutral"] <= 4
    with (prior / "blank_margins.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == (4 + 3) * 2
    with pytest.raises(FileExistsError):
        text_prior(output, tmp_path / "results", loader=lambda *a, **k: tiny_vlm)
    for bad in (sources[:1], [dict(sources[0], family="other"), sources[1]], [dict(sources[0], source="replace"), sources[1]]):
        with pytest.raises(ValueError):
            CaptionBindingConfig("x", str(binding), "m", sources=bad)


def test_aro_pairs_crop_to_the_object_region(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from experiments.iccv2027.caption_binding import load_caption_pairs

    rows = [{"image": _png("red"), "true_caption": "the red door and the tall man", "false_caption": "the tall door and the red man",
             "bbox": {"x": 10.0, "y": 20.0, "w": 100.0, "h": 50.0}, "obj1": "door", "obj2": "man", "attributes": ["red", "tall"]}]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "aro.parquet")
    item = load_caption_pairs(tmp_path / "aro.parquet", source="aro", family="binding", fmt="aro", n=None)[0]
    assert item["image"].size == (100, 50) and item["negative"] == "the tall door and the red man"
