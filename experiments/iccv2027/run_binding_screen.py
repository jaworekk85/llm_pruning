"""Wanda screen on the binding benchmark: constituent vs binding damage (exploratory).

Calibration: prompts (image + question, all eight probes) of the first
``calibration_groups`` discovery scenes. Evaluation: the configured split (validation by
default; test is refused), dense first, then each retained fraction of the language
decoder's projections (vision tower stays dense). Dense closed-set margins are the
difficulty covariate. Contrasts, per pruned condition, with source-scene bootstrap:

* binding - constituent damage (3 binding probes vs 4 constituent probes);
* in-scene - isolated colour-query damage (same question and answer; only the
  in-scene image needs binding);
each raw, margin-matched (exploratory bins from these margins) and margin-adjusted.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

import torch

from experiments.iccv2027.binding_scenes import (PROBE_KIND, VARIANTS, closed_set, load_jsonl, parse_answer,
                                                 record_image, validate_records)
from experiments.iccv2027.run_binding_baseline import dataset_provenance
from llm_pruning.margin_analysis import (cluster_bootstrap, margin_adjusted_effect, margin_matched_contrast,
                                         quantile_edges)
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.vision_language import (format_vision_prompt, generate_vision_answers, load_vision_model,
                                         vision_answer_margins)
from llm_pruning.wanda import WandaPruning, model_cost

FIELDS = ["condition", "retained_fraction", "id", "source_group_id", "variant", "probe_kind", "n_objects", "gold",
          "raw_answer", "parsed", "correct", "dense_margin"]
CONTRASTS = {"binding_vs_constituent": (lambda v: PROBE_KIND[v] == "binding", lambda v: PROBE_KIND[v] == "constituent"),
             "scene_vs_isolated_query": (lambda v: v == "color_query", lambda v: v == "color_query_isolated")}


@dataclass(frozen=True)
class BindingScreenConfig:
    name: str
    dataset_path: str
    model_name: str
    revision: str | None = None
    split: str = "validation"
    max_groups: int | None = None
    retained_fractions: tuple = (1.0, 0.7, 0.5)
    calibration_groups: int = 16
    calibration_batch_size: int = 4
    batch_size: int = 8
    max_new_tokens: int = 6
    n_bins: int = 5
    bootstrap_samples: int = 1000
    device: str | None = None
    dtype: str = "auto"
    local_files_only: bool = False
    seed: int = 2027
    fixture_run: bool = False

    def __post_init__(self):
        if self.split != "validation":
            raise ValueError("Evaluate on validation; discovery is calibration data and test stays locked")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", self.name):
            raise ValueError("name must be a simple directory name")
        fractions = tuple(float(f) for f in self.retained_fractions)
        if not fractions or fractions[0] != 1.0 or any(not 0 < f < 1 for f in fractions[1:]) or len(set(fractions)) != len(fractions):
            raise ValueError("retained_fractions must start with 1.0 (dense), then distinct values in (0, 1)")
        object.__setattr__(self, "retained_fractions", fractions)
        if self.calibration_groups < 1 or (self.max_groups is not None and self.max_groups < 1):
            raise ValueError("Group counts must be positive")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        if not Path(data["dataset_path"]).is_absolute():
            data["dataset_path"] = str((REPO_ROOT / data["dataset_path"]).resolve())
        return cls(**data)


def _groups(records, split, limit):
    chosen = sorted({r["source_group_id"] for r in records if r["split"] == split})
    keep = set(chosen[:limit] if limit else chosen)
    return [r for r in records if r["source_group_id"] in keep]


def cohorts(config):
    records = load_jsonl(config.dataset_path)
    validate_records(records)
    evaluation = _groups(records, config.split, config.max_groups)
    calibration = _groups(records, "discovery", config.calibration_groups)
    if not evaluation or not calibration:
        raise ValueError("Empty evaluation or calibration cohort")
    return calibration, evaluation


def calibration_batches(loaded, records, batch_size):
    batches, tokenizer = [], loaded.tokenizer
    previous, tokenizer.padding_side = tokenizer.padding_side, "right"
    try:
        for start in range(0, len(records), batch_size):
            chunk = records[start:start + batch_size]
            texts = [format_vision_prompt(loaded.processor, r["question"]) for r in chunk]
            batch = loaded.processor(text=texts, images=[record_image(r) for r in chunk], padding=True, return_tensors="pt")
            batches.append({k: v.to(loaded.device) for k, v in batch.items()})
    finally:
        tokenizer.padding_side = previous
    return batches


def evaluate(loaded, records, images, config):
    raw = generate_vision_answers(loaded, images, [r["question"] for r in records], batch_size=config.batch_size,
                                  max_new_tokens=config.max_new_tokens)
    return [(text.strip(), parse_answer(text, r["answer_type"])) for r, text in zip(records, raw, strict=True)]


def contrast_rows(rows, dense, target, reference):
    out = []
    for r in rows:
        if target(r["variant"]) or reference(r["variant"]):
            out.append({"cluster": r["source_group_id"], "margin": r["dense_margin"], "is_target": bool(target(r["variant"])),
                        "dense_correct": dense[r["id"]], "pruned_correct": r["correct"]})
    return out


def analyse(rows, dense, config):
    results = {}
    for condition in sorted({r["condition"] for r in rows if r["retained_fraction"] < 1}):
        subset = [r for r in rows if r["condition"] == condition]
        per_variant = {v: sum(dense[r["id"]] - r["correct"] for r in subset if r["variant"] == v)
                       / sum(r["variant"] == v for r in subset) for v in VARIANTS}
        entry = {"damage_by_variant": per_variant}
        for name, (target, reference) in CONTRASTS.items():
            crow = contrast_rows(subset, dense, target, reference)
            edges = quantile_edges([r["margin"] for r in crow], config.n_bins)
            boot = dict(samples=config.bootstrap_samples, seed=config.seed)
            entry[name] = {
                "raw": cluster_bootstrap(crow, lambda x: margin_matched_contrast(x, [])["raw_difference"], **boot),
                "margin_matched": {**margin_matched_contrast(crow, edges), "interval": cluster_bootstrap(
                    crow, lambda x: margin_matched_contrast(x, edges)["estimate"], **boot)},
                "margin_adjusted": margin_adjusted_effect(crow)}
        results[condition] = entry
    return results


def _clean(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _f(x):
    return "n/a" if x is None or not math.isfinite(x) else f"{x:+.3f}"


def run_screen(config, results_root=REPO_ROOT / "results"):
    output = Path(results_root) / config.name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    calibration, records = cohorts(config)
    if not config.fixture_run and config.revision is None:
        raise ValueError("Pin an immutable model revision before a pretrained research run")
    with RunArtifacts(output, REPO_ROOT, asdict(config), run_kind="binding_wanda_screen",
                      dataset={**file_fingerprint(Path(config.dataset_path)), **dataset_provenance(config)},
                      model={"identifier": config.model_name, "requested_revision": config.revision},
                      pruning_scope="language decoder q/k/v/o/gate/up/down; vision tower and merger dense",
                      fixture_run=config.fixture_run) as run:
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        loaded = load_vision_model(config.model_name, device=config.device, dtype=config.dtype,
                                   revision=config.revision, local_files_only=config.local_files_only)
        run.manifest["model"].update(resolved_revision=getattr(loaded.model.config, "_commit_hash", None),
                                     device=str(loaded.device), dtype=str(loaded.model.dtype))
        run.write_json("manifest.json", run.manifest)
        images = [record_image(r) for r in records]
        sets = [closed_set(r) for r in records]
        margins = vision_answer_margins(loaded, images, [r["question"] for r in records], [g for g, _ in sets],
                                        [a for _, a in sets], batch_size=config.batch_size)
        batches = calibration_batches(loaded, calibration, config.calibration_batch_size)
        rows, reports = [], {}
        for fraction in config.retained_fractions:
            condition = "dense" if fraction == 1.0 else f"wanda_retained{fraction:g}"
            if fraction == 1.0:
                answers = evaluate(loaded, records, images, config)
            else:
                with WandaPruning(loaded.model) as pruning:
                    report = pruning.apply(batches, 1.0 - fraction)
                    cost = model_cost(loaded.model)
                    reports[condition] = {"prunable_nonzero_fraction": cost["prunable_nonzero_count"]
                                          / cost["prunable_parameter_count"], "projections": len(report["projections"])}
                    answers = evaluate(loaded, records, images, config)
            for r, (text, parsed), m in zip(records, answers, margins, strict=True):
                rows.append({"condition": condition, "retained_fraction": fraction, "id": r["id"],
                             "source_group_id": r["source_group_id"], "variant": r["variant"],
                             "probe_kind": r["probe_kind"], "n_objects": r["n_objects"], "gold": r["answer"],
                             "raw_answer": text, "parsed": parsed, "correct": int(parsed == r["answer"]),
                             "dense_margin": m["margin"]})
        with (output / "decisions.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        dense = {r["id"]: r["correct"] for r in rows if r["condition"] == "dense"}
        results = analyse(rows, dense, config)
        accuracy = {c: {k: sum(r["correct"] for r in rows if r["condition"] == c and r["probe_kind"] == k)
                        / sum(r["condition"] == c and r["probe_kind"] == k for r in rows)
                        for k in ("constituent", "binding", "control")}
                    for c in dict.fromkeys(r["condition"] for r in rows)}
        run.write_json("analysis.json", _clean({"accuracy_by_kind": accuracy, "pruning": reports, "contrasts": results,
                                                "edges": "per-contrast quantiles of these dense margins (exploratory)"}))
        lines = ["# Binding Wanda screen (exploratory)", "", "Status: complete.",
                 f"Model {config.model_name} @ {config.revision}; eval {config.split}, "
                 f"{len({r['source_group_id'] for r in records})} scenes; calibration {config.calibration_groups} discovery scenes.",
                 "Pruned: language decoder projections only; vision tower dense.", "",
                 "| Condition | Constituent | Binding | Isolated control |", "|---|---|---|---|"]
        lines += [f"| {c} | {a['constituent']:.3f} | {a['binding']:.3f} | {a['control']:.3f} |" for c, a in accuracy.items()]
        lines += ["", "Damage contrasts (target minus reference damage; positive = binding hurt more):",
                  "| Condition | Contrast | Raw [CI] | Margin-matched [CI] | Adjusted log-odds |", "|---|---|---|---|---|"]
        for c, entry in results.items():
            for name in CONTRASTS:
                e = entry[name]
                raw, mm = e["raw"], e["margin_matched"]
                lines.append(f"| {c} | {name} | {_f(raw['estimate'])} [{_f(raw['ci_low'])}, {_f(raw['ci_high'])}] | "
                             f"{_f(mm['estimate'])} [{_f(mm['interval']['ci_low'])}, {_f(mm['interval']['ci_high'])}] | "
                             f"{_f(e['margin_adjusted']['coefficient'])} ({e['margin_adjusted']['status']}) |")
        lines += ["", "Exploratory: bins from these margins, percentile intervals, no multiplicity correction."]
        run.complete(lines[:40], record_count=len(rows), conditions=list(accuracy))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--validate-only", action="store_true", help="Check config and cohorts; no model.")
    args = parser.parse_args()
    config = BindingScreenConfig.load(args.config)
    if args.validate_only:
        calibration, records = cohorts(config)
        print(f"Valid: eval {len(records)} records ({config.split}); calibration {len(calibration)} prompts "
              f"(discovery); fractions {list(config.retained_fractions)}; no model loaded.")
        return
    output = run_screen(config, args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
