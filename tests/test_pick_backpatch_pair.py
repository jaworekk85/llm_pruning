import csv
import json

import pytest

from experiments.icml2027.pick_backpatch_pair import pick_pair


def write(tmp_path, split, rows):
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "complete", "config": {"split": split}}))
    with (tmp_path / "backpatch.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model_state", "patch", "target", "source", "acc_composed", "acc_b"])
        writer.writeheader()
        writer.writerows(rows)


def test_pick_pair_penalizes_b_loss_and_prefers_small_gap(tmp_path):
    row = lambda p, t, s, c, b, m="pruned": dict(model_state=m, patch=p, target=t, source=s, acc_composed=c, acc_b=b)
    write(tmp_path, "discovery", [row("none", "", "", .4, .9), row("own", 2, 6, .9, .6), row("own", 4, 8, .8, .9),
                                  row("own", 6, 8, .8, .9), row("own", 0, 2, .99, .9, m="dense")])
    assert pick_pair(tmp_path) == (6, 8)
    write(tmp_path, "validation", [row("none", "", "", .4, .9), row("own", 2, 6, .9, .9)])
    with pytest.raises(ValueError):
        pick_pair(tmp_path)
