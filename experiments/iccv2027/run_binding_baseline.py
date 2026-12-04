"""Dense competence check on the binding benchmark (go/no-go before any compression).

Greedy short answers (parsed against the closed answer set) and, optionally, closed-set
teacher-forced margins for every probe. Reports accuracy per probe variant and object
count against the competence gate. Dense model only; the test split is refused.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

import torch

from experiments.iccv2027.binding_scenes import (VARIANTS, closed_set, load_jsonl, parse_answer,
                                                 record_image, validate_records)
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.vision_language import (SCORE_DEFINITION, generate_vision_answers, load_vision_model,
                                         vision_answer_margins)

GATE = 0.90
FIELDS = ["id", "source_group_id", "variant", "probe_kind", "n_objects", "gold", "raw_answer", "parsed",
          "correct", "margin", "best_alternative"]


@dataclass(frozen=True)
class BindingBaselineConfig:
    name: str
    dataset_path: str
    model_name: str
    revision: str | None = None
    split: str = "discovery"
    max_groups: int | None = None
    batch_size: int = 8
    max_new_tokens: int = 6
    compute_margins: bool = True
    device: str | None = None
    dtype: str = "auto"
    local_files_only: bool = False
    seed: int = 2027
    fixture_run: bool = False

    def __post_init__(self):
        if self.split not in ("discovery", "validation"):
            raise ValueError("Split must be discovery or validation; test stays locked")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", self.name):
            raise ValueError("name must be a simple directory name")
        if self.max_groups is not None and self.max_groups < 1:
            raise ValueError("max_groups must be positive")

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        dataset = Path(data["dataset_path"])
        if not dataset.is_absolute():
            data["dataset_path"] = str((REPO_ROOT / dataset).resolve())
        return cls(**data)


def dataset_provenance(config):
    """Benchmark version/shapes from the dataset build manifest (written by build_binding_scenes.py)."""
    manifest = Path(config.dataset_path).parent / "manifest.json"
    if not manifest.exists():
        raise ValueError(f"Dataset build manifest missing: {manifest}")
    built = json.loads(manifest.read_text(encoding="utf-8"))
    if built.get("status") != "complete":
        raise ValueError("Dataset build is not complete")
    return {k: built["config"][k] for k in ("benchmark_version", "renderer_version", "shapes", "layout")
            if k in built["config"]}


def select_records(config):
    records = load_jsonl(config.dataset_path)
    validate_records(records)
    chosen = [r for r in records if r["split"] == config.split]
    groups = sorted({r["source_group_id"] for r in chosen})
    if config.max_groups is not None:
        groups = groups[:config.max_groups]
    keep = set(groups)
    chosen = [r for r in chosen if r["source_group_id"] in keep]
    if not chosen:
        raise ValueError(f"No records for split {config.split}")
    return chosen


def accuracy_table(rows):
    counts = sorted({int(r["n_objects"]) for r in rows})
    table = {}
    for variant in VARIANTS:
        cells = {}
        for n in [*counts, "all"]:
            subset = [r for r in rows if r["variant"] == variant and (n == "all" or int(r["n_objects"]) == n)]
            cells[str(n)] = sum(r["correct"] for r in subset) / len(subset) if subset else None
        table[variant] = cells
    return counts, table


def run_baseline(config, results_root=REPO_ROOT / "results"):
    output = Path(results_root) / f"{config.name}_dense"
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    records = select_records(config)
    if not config.fixture_run and config.revision is None:
        raise ValueError("Pin an immutable model revision before a pretrained research run")
    with RunArtifacts(output, REPO_ROOT, asdict(config), run_kind="binding_dense_baseline",
                      dataset={**file_fingerprint(Path(config.dataset_path)), **dataset_provenance(config)},
                      model={"identifier": config.model_name, "requested_revision": config.revision},
                      measurement_definitions={"margin": "gold minus best closed-set alternative; " + SCORE_DEFINITION,
                                               "parse": "first word in the closed answer set, else wrong"},
                      fixture_run=config.fixture_run) as run:
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        loaded = load_vision_model(config.model_name, device=config.device, dtype=config.dtype,
                                   revision=config.revision, local_files_only=config.local_files_only)
        run.manifest["model"].update(resolved_revision=getattr(loaded.model.config, "_commit_hash", None),
                                     device=str(loaded.device), dtype=str(loaded.model.dtype))
        run.write_json("manifest.json", run.manifest)
        images = [record_image(r) for r in records]
        questions = [r["question"] for r in records]
        raw = generate_vision_answers(loaded, images, questions, batch_size=config.batch_size,
                                      max_new_tokens=config.max_new_tokens)
        margins = [None] * len(records)
        if config.compute_margins:
            sets = [closed_set(r) for r in records]
            margins = vision_answer_margins(loaded, images, questions, [g for g, _ in sets], [a for _, a in sets],
                                            batch_size=config.batch_size)
        rows = []
        for r, text, m in zip(records, raw, margins, strict=True):
            parsed = parse_answer(text, r["answer_type"])
            rows.append({"id": r["id"], "source_group_id": r["source_group_id"], "variant": r["variant"],
                         "probe_kind": r["probe_kind"], "n_objects": r["n_objects"], "gold": r["answer"],
                         "raw_answer": text.strip(), "parsed": parsed, "correct": int(parsed == r["answer"]),
                         "margin": None if m is None else m["margin"],
                         "best_alternative": None if m is None else m["best_alternative"]})
        with (output / "decisions.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        counts, table = accuracy_table(rows)
        passed = {v: table[v]["all"] >= GATE for v in VARIANTS}
        unparsed = sum(r["parsed"] is None for r in rows) / len(rows)
        gap = table["color_query_isolated"]["all"] - table["color_query"]["all"]
        header = "| Variant | " + " | ".join(f"n={n}" for n in counts) + " | All | Gate |"
        lines = ["# Binding dense baseline", "", "Status: complete.",
                 f"Model {config.model_name} @ {config.revision}; split {config.split}; "
                 f"groups {len({r['source_group_id'] for r in rows})}; records {len(rows)}.",
                 f"Unparsed answers: {unparsed:.3f} (counted wrong).", "", header,
                 "|---" * (len(counts) + 3) + "|"]
        for v in VARIANTS:
            cells = " | ".join(f"{table[v][str(n)]:.3f}" for n in counts)
            lines.append(f"| {v} | {cells} | {table[v]['all']:.3f} | {'pass' if passed[v] else 'FAIL'} |")
        lines += ["", f"Binding gap (isolated - in-scene colour query): {gap:+.3f}.",
                  f"Competence gate ({GATE:.2f} on every variant): {'PASSED' if all(passed.values()) else 'FAILED'}.",
                  "Dense only; descriptive, no uncertainty. Compression only after the gate passes."]
        run.write_json("accuracy.json", {"gate": GATE, "by_variant": table, "passed": passed,
                                         "unparsed_rate": unparsed, "binding_gap": gap})
        run.complete(lines, record_count=len(rows), gate_passed=all(passed.values()))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--validate-only", action="store_true", help="Check config, data and rendering; no model.")
    args = parser.parse_args()
    config = BindingBaselineConfig.load(args.config)
    if args.validate_only:
        records = select_records(config)
        size = record_image(records[0]).size
        print(f"Valid: {len(records)} records, {len({r['source_group_id'] for r in records})} groups "
              f"({config.split}); image {size[0]}x{size[1]}; no model loaded.")
        return
    output = run_baseline(config, args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
