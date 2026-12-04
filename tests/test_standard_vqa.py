"""POPE/GQA loaders, scoring and the standard-VQA compression runner (tiny model, local parquet)."""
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
