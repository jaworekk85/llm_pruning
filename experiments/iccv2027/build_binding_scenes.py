"""Build the synthetic attribute-binding benchmark (specs only; images render on demand).

Writes ``records.jsonl``, manifest, audit and summary into a fresh directory, and
optionally a few preview PNGs (``--preview N``, discovery split only) for inspection.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from experiments.iccv2027.binding_scenes import (BENCHMARK_VERSION, SHAPE_SETS, VARIANTS, build_records,
                                                 dataset_info, record_image,
                                                 write_jsonl)
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint


def build_dataset(output_dir, *, groups_per_split=192, object_counts=None, seed=2027, preview=0,
                  version=BENCHMARK_VERSION):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Dataset directory already exists: {output_dir}")
    info = dataset_info(version)
    object_counts = tuple(object_counts or info["default_object_counts"])
    records = build_records(groups_per_split=groups_per_split, object_counts=tuple(object_counts), seed=seed,
                            version=version)
    config = {**info, "groups_per_split": groups_per_split, "object_counts": list(object_counts),
              "seed": seed, "preview": preview}
    with RunArtifacts(output_dir, REPO_ROOT, config, run_kind="binding_scenes_dataset") as run:
        write_jsonl(output_dir / "records.jsonl", records)
        groups = {r["source_group_id"]: r for r in records}
        audit = {**info,
                 "groups_per_split": dict(Counter(r["split"] for r in groups.values())),
                 "groups_per_object_count": dict(Counter(str(r["n_objects"]) for r in groups.values())),
                 "color_query_answers": dict(Counter(r["answer"] for r in records if r["variant"] == "color_query")),
                 "gold_answers_and_split_isolation": "passed", "pretrained_competence": "not_evaluated"}
        run.write_json("audit.json", audit)
        if preview:
            (output_dir / "preview").mkdir()
            shown = [r for r in records if r["split"] == "discovery"][:preview * len(VARIANTS)]
            for r in shown:
                if r["variant"] in ("shape_present", "color_query_isolated"):
                    record_image(r).save(output_dir / "preview" / f"{r['id']}.png")
        run.complete(["# Binding scenes benchmark", "", "Status: complete; no model inference.",
                      f"Version {info['benchmark_version']}, renderer {info['renderer_version']}; shapes {info['shapes']}; "
                      f"records: {len(records)}.",
                      f"Source groups per split: {audit['groups_per_split']}; per object count: "
                      f"{audit['groups_per_object_count']}.",
                      "Each group: 4 constituent probes, 3 binding probes, 1 isolated-object control.",
                      "Gold answers recomputed from scene specs; no scene crosses splits.",
                      "Model competence unvalidated: run run_binding_baseline.py (dense) first."],
                     dataset=file_fingerprint(output_dir / "records.jsonl"), **audit)
    return output_dir / "records.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--groups-per-split", type=int, default=192)
    parser.add_argument("--object-counts", type=int, nargs="+", help="Default: per benchmark version")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--version", choices=sorted(SHAPE_SETS), default=BENCHMARK_VERSION)
    parser.add_argument("--preview", type=int, default=0, help="Save PNGs for the first N discovery groups")
    args = parser.parse_args()
    path = build_dataset(args.output_dir, groups_per_split=args.groups_per_split,
                         object_counts=args.object_counts, seed=args.seed, preview=args.preview,
                         version=args.version)
    print((path.parent / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
