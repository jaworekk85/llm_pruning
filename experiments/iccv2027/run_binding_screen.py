"""Compression screen on the binding benchmark: constituent vs binding damage (exploratory).

Conditions: dense, then each entry of ``compressions`` ({method, level, scope}):
``wanda`` / ``magnitude`` pruning (level = retained fraction of each projection row) or
``rtn`` or AWQ-style ``awq`` weight quantization (level = bits), applied to the language decoder or the
vision tower (``scope``). Without ``compressions``, Wanda on the language decoder at each
``retained_fractions`` value (the original screen). Wanda calibration: prompts (image +
question, all eight probes) of the first ``calibration_groups`` discovery scenes.
Evaluation: the configured split (validation; test is refused). Dense closed-set margins
are the difficulty covariate. Contrasts, per compressed condition, with scene bootstrap:

* binding - constituent damage (3 binding probes vs 4 constituent probes);
* in-scene - isolated colour-query damage (same question and answer; only the
  in-scene image needs binding);
each raw, margin-matched (exploratory bins from these margins) and margin-adjusted.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
from llm_pruning.wanda import PARTS, WandaPruning, model_cost
from llm_pruning.weight_compression import ActivationAwareQuantization, MagnitudePruning, MatchedNoise, RoundToNearest

METHODS = ("wanda", "magnitude", "rtn", "awq", "noise")
QUANTIZERS = ("rtn", "awq", "noise")  # level = bits (noise: RTN-matched at those bits)
CALIBRATED = ("wanda", "awq")  # need calibration batches
FIELDS = ["condition", "method", "scope", "level", "retained_fraction", "id", "source_group_id", "variant", "probe_kind", "n_objects", "gold",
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
    compressions: tuple | None = None
    rtn_group_size: int = 128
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
        if self.compressions is None:
            specs = [{"method": "wanda", "level": f, "scope": "language"} for f in fractions[1:]]
        else:
            if fractions != (1.0, 0.7, 0.5):
                raise ValueError("Give either retained_fractions (Wanda only) or compressions, not both")
            specs = [dict(c) for c in self.compressions]
        for spec in specs:
            keys = {"method", "level", "scope"} | ({"seed"} if spec.get("method") == "noise" else set())
            if set(spec) != keys or spec["method"] not in METHODS or spec["scope"] not in PARTS:
                raise ValueError(f"Bad compression spec (noise also needs an integer seed): {spec}")
            if spec["method"] == "noise" and type(spec["seed"]) is not int:
                raise ValueError("Noise seed must be an integer")
            if spec["method"] in QUANTIZERS and (type(spec["level"]) is not int or not 2 <= spec["level"] <= 8):
                raise ValueError("Quantizer level is an integer bit width in [2, 8]")
            if spec["method"] not in QUANTIZERS and not 0 < float(spec["level"]) < 1:
                raise ValueError("Pruning level is a retained fraction in (0, 1)")
        names = [condition_name(s) for s in specs]
        if not specs or len(set(names)) != len(names):
            raise ValueError("Compressions must be nonempty and distinct")
        object.__setattr__(self, "compressions", tuple(specs))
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


def condition_name(spec):
    """Condition label; language-decoder Wanda keeps the original screen's names."""
    method, level = spec["method"], spec["level"]
    name = f"{method}_w{level}" if method in QUANTIZERS else f"{method}_retained{float(level):g}"
    if method == "noise":
        name += f"_s{spec['seed']}"
    return name if spec["scope"] == "language" else f"{name}_vision"


@contextmanager
def compressed(loaded, spec, batches, config):
    """Apply one compression inside a reversible context; yields a short report."""
    method, level, scope = spec["method"], spec["level"], spec["scope"]
    context = {"wanda": WandaPruning, "magnitude": MagnitudePruning, "rtn": RoundToNearest,
               "awq": ActivationAwareQuantization, "noise": MatchedNoise}[method](loaded.model, scope)
    with context:
        if method == "wanda":
            report = context.apply(batches, 1.0 - float(level))
        elif method == "magnitude":
            report = context.apply(1.0 - float(level))
        elif method == "rtn":
            report = context.apply(level, group_size=config.rtn_group_size)
        elif method == "noise":
            report = context.apply(level, group_size=config.rtn_group_size, seed=spec["seed"])
        else:
            report = context.apply(batches, level, group_size=config.rtn_group_size, seed=config.seed)
        cost = model_cost(loaded.model, context.groups)
        summary = {"method": report["method"], "scope": scope, "projections": len(report["projections"]),
                   "prunable_nonzero_fraction": cost["prunable_nonzero_count"] / cost["prunable_parameter_count"]}
        if method in ("rtn", "noise"):
            errors = [p["relative_frobenius_error"] for p in report["projections"]]
            summary["mean_relative_weight_error"] = sum(errors) / len(errors)
        if method == "awq":
            summary["mean_error_ratio_vs_rtn"] = report["mean_error_ratio_vs_rtn"]
            summary["mean_alpha"] = sum(p["alpha"] for p in report["projections"]) / len(report["projections"])
        yield summary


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
    for condition in sorted({r["condition"] for r in rows if r["condition"] != "dense"}):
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
    with RunArtifacts(output, REPO_ROOT, asdict(config), run_kind="binding_compression_screen",
                      dataset={**file_fingerprint(Path(config.dataset_path)), **dataset_provenance(config)},
                      model={"identifier": config.model_name, "requested_revision": config.revision},
                      compression_scope="per condition: language decoder q/k/v/o/gate/up/down or vision blocks "
                                        "qkv/proj/fc1/fc2; the other part, embeddings, merger and lm_head dense",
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
        needs_calibration = any(s["method"] in CALIBRATED for s in config.compressions)
        batches = calibration_batches(loaded, calibration, config.calibration_batch_size) if needs_calibration else None
        rows, reports = [], {}
        for spec in [None, *config.compressions]:
            if spec is None:
                condition, answers = "dense", evaluate(loaded, records, images, config)
                spec = {"method": "dense", "level": None, "scope": None}
            else:
                condition = condition_name(spec)
                with compressed(loaded, spec, batches, config) as reports[condition]:
                    answers = evaluate(loaded, records, images, config)
            fraction = 1.0 if spec["method"] == "dense" else (None if spec["method"] in QUANTIZERS else float(spec["level"]))
            for r, (text, parsed), m in zip(records, answers, margins, strict=True):
                rows.append({"condition": condition, "method": spec["method"], "scope": spec["scope"],
                             "level": spec["level"], "retained_fraction": fraction, "id": r["id"],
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
        conditions = list(dict.fromkeys(r["condition"] for r in rows))

        def mean_correct(c, keep):
            chosen = [r["correct"] for r in rows if r["condition"] == c and keep(r)]
            return sum(chosen) / len(chosen)

        accuracy = {c: {k: mean_correct(c, lambda r, k=k: r["probe_kind"] == k) for k in ("constituent", "binding", "control")}
                    for c in conditions}
        by_variant = {c: {v: mean_correct(c, lambda r, v=v: r["variant"] == v) for v in VARIANTS} for c in conditions}
        run.write_json("analysis.json", _clean({"accuracy_by_kind": accuracy, "accuracy_by_variant": by_variant,
                                                "compression": reports, "contrasts": results,
                                                "edges": "per-contrast quantiles of these dense margins (exploratory)"}))
        lines = ["# Binding compression screen (exploratory)", "", "Status: complete.",
                 f"Model {config.model_name} @ {config.revision}; eval {config.split}, "
                 f"{len({r['source_group_id'] for r in records})} scenes; Wanda calibration {config.calibration_groups} "
                 "discovery scenes. `_vision` = vision tower compressed (language dense); otherwise the reverse.", "",
                 "| Condition | Constituent | Binding | Lure | Colour query | Isolated |", "|---|---|---|---|---|---|"]
        lines += [f"| {c} | {a['constituent']:.3f} | {a['binding']:.3f} | {by_variant[c]['conjunction_lure']:.3f} | "
                  f"{by_variant[c]['color_query']:.3f} | {a['control']:.3f} |" for c, a in accuracy.items()]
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
              f"(discovery); conditions {['dense', *map(condition_name, config.compressions)]}; no model loaded.")
        return
    output = run_screen(config, args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
