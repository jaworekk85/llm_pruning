"""Pick one back-patching layer pair T:S from a DISCOVERY sweep (``backpatch.csv``), by a fixed rule.

Rule: among pruned-model rows with the episode's own later-layer state (patch ``own``), maximize
composed accuracy minus any loss of B accuracy relative to the unpatched pruned model; ties go to the
smaller gap, then the earlier target. Prints ``T:S`` only. Refuses non-discovery runs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def pick_pair(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config"]["split"] != "discovery" or manifest.get("status") != "complete":
        raise ValueError("Pick pairs only from a complete discovery sweep")
    with (run_dir / "backpatch.csv").open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["model_state"] == "pruned"]
    base_b = next(float(r["acc_b"]) for r in rows if r["patch"] == "none")
    scored = [(float(r["acc_composed"]) - max(0.0, base_b - float(r["acc_b"])),
               -(int(r["source"]) - int(r["target"])), -int(r["target"]), int(r["target"]), int(r["source"]))
              for r in rows if r["patch"] == "own"]
    if not scored:
        raise ValueError("No own-state rows in the sweep")
    *_, target, source = max(scored)
    return target, source


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    target, source = pick_pair(parser.parse_args().run_dir)
    print(f"{target}:{source}")


if __name__ == "__main__":
    main()
