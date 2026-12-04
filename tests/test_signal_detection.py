"""Signal detection scores and the binding SDT reanalysis (synthetic decisions, no model)."""
import csv
import json

import pytest

from llm_pruning.signal_detection import detection_scores, scores_from_correct


def test_detection_scores_separate_sensitivity_from_bias():
    unbiased = detection_scores(80, 100, 20, 100)
    assert unbiased["criterion"] == pytest.approx(0, abs=1e-12) and unbiased["d_prime"] > 1.5
    liberal = detection_scores(95, 100, 50, 100)
    assert liberal["criterion"] < 0
    perfect = detection_scores(10, 10, 0, 10)
    assert perfect["d_prime"] == pytest.approx(2 * 1.6906, abs=1e-3)  # log-linear: (10.5/11) vs (0.5/11)
    assert scores_from_correct([1, 1, 0], [1, 0]) == detection_scores(2, 3, 1, 2)
    for bad in ((5, 4, 0, 4), (1, 0, 0, 1), (1.0, 2, 0, 2)):
        with pytest.raises(ValueError):
            detection_scores(*bad)
    with pytest.raises(ValueError):
        scores_from_correct([2], [1])


def _write_screen(path, flips):
    """Dense: binding 90% hits / 10% false alarms; compressed condition flips some answers."""
    path.mkdir()
    rows = []
    for g in range(40):
        gid = f"validation.g{g:04d}.n2"
        for variant in ("conjunction_true", "conjunction_lure", "shape_present", "shape_absent", "color_present",
                        "color_absent"):
            dense = 0 if (variant.startswith("conjunction") and g % 10 == 0) else 1
            for condition in ("dense", "comp"):
                correct = flips.get((variant, g), dense) if condition == "comp" else dense
                rows.append({"condition": condition, "id": f"{gid}.{variant}", "source_group_id": gid,
                             "variant": variant, "correct": correct})
    with (path / "decisions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (path / "manifest.json").write_text(json.dumps({"status": "complete", "git": {"commit": "x"}}), encoding="utf-8")


def test_sdt_reanalysis_reports_criterion_shift(tmp_path):
    from experiments.iccv2027.analyse_binding_sdt import run

    # Pure "yes" shift: the missed true conjunctions become hits and as many lures become false alarms.
    flips = {("conjunction_true", g): 1 for g in range(0, 40, 10)}
    flips.update({("conjunction_lure", g): 0 for g in (1, 2, 3, 4, 5, 6, 7, 8)})
    _write_screen(tmp_path / "screen", flips)
    output = run(tmp_path / "screen", tmp_path / "results", samples=50)
    sdt = json.loads((output / "sdt.json").read_text(encoding="utf-8"))["comp"]
    assert sdt["binding"]["criterion_change"]["estimate"] < 0  # more liberal
    assert sdt["constituent"]["d_prime_change"]["estimate"] == pytest.approx(0)
    assert sdt["binding"]["compressed"]["hit_rate"] == 1.0
    assert len((output / "summary.md").read_text(encoding="utf-8").splitlines()) <= 40
    with pytest.raises(FileExistsError):
        run(tmp_path / "screen", tmp_path / "results", samples=50)
