"""Which task features predict composed failure after pruning (CPU only, exploratory).

Joins a finished screen's ``decisions.csv`` with its dataset's symbolic cases and the
dense margins (``compute_composition_margins.py``). For the chosen retained fractions it
pools pruned conditions and, among dense-correct reference episodes, relates composed
failure (and, for contrast, staged-chain failure) to generator features: layout, target
position, value-table position, line distance between the two hops, number collisions,
carry (lookup_add) and dense margins. Reports per-level failure rates, a Firth logistic
model with condition fixed effects and source-group bootstrap intervals, and per-episode
fragility (how many conditions broke it). Hypothesis generation only: features chosen
here must be re-tested on a held-out split before any claim.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from experiments.icml2027.analyze_composition_margins import (_clean, _manifest, check_alignment, load_decisions,
                                                              load_margins)
from llm_pruning.margin_analysis import firth_logistic_fit
from llm_pruning.run_artifacts import RunArtifacts

DEFINITION = ("Rows: (pruned condition, dense-correct reference episode). Outcome: pruned failure of composed "
              "(target) or staged chain (contrast). Features from the symbolic case; margins dense, teacher-forced.")


def episode_features(record):
    """Generator features of one reference episode (from its composed record)."""
    m = record["metadata"]
    case, family = m["symbolic_case"], m["task_family"]
    names = [name for name, _ in case["entities"]]
    entity_pos = names.index(case["target_entity"])
    intermediate = int(m["gold_intermediate"])
    n = len(names)
    features = {"rows_layout": int(m["template_id"] == "rows"), "entity_pos": entity_pos,
                "entity_last": int(entity_pos == n - 1), "entity_first": int(entity_pos == 0)}
    if family == "lookup_lookup":
        codes = [code for code, _ in case["values"]]
        values = [value for _, value in case["values"]]
        value_pos = codes.index(intermediate)
        header = 1 if m["template_id"] == "rows" else 0
        features.update({"value_pos": value_pos,
                         "hop_lines": (n - 1 - entity_pos) + 1 + header + value_pos,
                         "code_also_value": int(intermediate in values),
                         "final_also_code": int(int(record["target"]) in [c for _, c in case["entities"]])})
    else:
        features.update({"carry": int(bool(m["carry"])), "addend": case["addend"]})
    return features


def load_features(dataset, split):
    features = {}
    with Path(dataset).open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            m = record["metadata"]
            if record["split"] == split and m["case_role"] == "reference" and m["variant"] == "composed":
                features[m["episode_id"]] = episode_features(record)
    return features


def build_rows(features, margins, dense, conditions, variant):
    rows = []
    for condition, pruned in sorted(conditions.items()):
        for episode, f in sorted(features.items()):
            key = (episode, variant)
            if dense.get(key) != 1:
                continue
            margin = margins[episode]["composed"] if variant == "composed" else min(margins[episode]["a"],
                                                                                   margins[episode]["b"])
            rows.append({"cluster": margins[episode]["cluster"], "episode": episode, "condition": condition,
                         "failed": 1 - pruned[key], "margin": margin, **f})
    return rows


def level_table(rows_by_variant, feature):
    table = {}
    for variant, rows in rows_by_variant.items():
        groups = defaultdict(list)
        for row in rows:
            groups[row[feature]].append(row["failed"])
        for level, fails in groups.items():
            table.setdefault(level, {})[variant] = {"n": len(fails), "fail_rate": float(np.mean(fails))}
    return dict(sorted(table.items()))


def firth_model(rows, predictors, *, samples, seed):
    conditions = sorted({r["condition"] for r in rows})

    def design(subset):
        cols = [[1.0] * len(subset)]
        for name in predictors:
            values = np.array([float(r[name]) for r in subset])
            sd = values.std()
            cols.append(list((values - values.mean()) / sd) if sd > 0 else [0.0] * len(subset))
        for condition in conditions[1:]:
            cols.append([float(r["condition"] == condition) for r in subset])
        return np.array(cols).T, np.array([r["failed"] for r in subset])

    def fit(subset):
        x, y = design(subset)
        if len(set(y.tolist())) < 2:
            return None
        beta, converged = firth_logistic_fit(x, y)
        return beta[1:1 + len(predictors)] if converged else None

    estimate = fit(rows)
    clusters = defaultdict(list)
    for row in rows:
        clusters[row["cluster"]].append(row)
    keys = sorted(clusters)
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        beta = fit([row for key in rng.choices(keys, k=len(keys)) for row in clusters[key]])
        if beta is not None:
            draws.append(beta)
    draws = np.array(draws)
    out = {}
    for i, name in enumerate(predictors):
        low, high = (np.quantile(draws[:, i], [0.025, 0.975]) if len(draws) else (math.nan, math.nan))
        out[name] = {"log_odds_per_sd": float(estimate[i]) if estimate is not None else math.nan,
                     "ci_low": float(low), "ci_high": float(high)}
    return {"coefficients": out, "valid_bootstrap": len(draws), "samples": samples,
            "failures": int(sum(r["failed"] for r in rows)), "rows": len(rows)}


def run_analysis(screen_dir, margins_dir, dataset, experiment_name, results_root=REPO_ROOT / "results", *,
                 retained=(0.5, 0.4), bootstrap_samples=500, seed=2027):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", experiment_name or ""):
        raise ValueError("experiment_name must be a simple directory name")
    output = results_root / experiment_name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    alignment = check_alignment(margins_dir, screen_dir)
    digest = hashlib.sha256(Path(dataset).read_bytes()).hexdigest()
    if digest != alignment["dataset_sha256"]:
        raise ValueError("Dataset bytes differ from the screen's dataset")
    split = _manifest(screen_dir)["config"]["split"]
    features = load_features(dataset, split)
    margins = load_margins(margins_dir)
    dense, conditions = load_decisions(screen_dir)
    fractions = {c: float(c.rsplit("retained", 1)[1]) for c in conditions}
    chosen = {c: v for c, v in conditions.items() if any(abs(fractions[c] - r) < 1e-6 for r in retained)}
    if not chosen:
        raise ValueError(f"No pruned condition at retained fractions {retained}")
    if set(features) != set(margins):
        raise ValueError("Dataset and margin cohorts differ")
    rows = {v: build_rows(features, margins, dense, chosen, v) for v in ("composed", "staged")}
    feature_names = [k for k in next(iter(features.values())) if k != "entity_pos"]
    predictors = [k for k in feature_names if k not in ("entity_first",)] + ["margin"]
    settings = {"screen_dir": str(screen_dir), "margins_dir": str(margins_dir), "dataset": str(dataset),
                "retained_fractions": list(retained), "bootstrap_samples": bootstrap_samples, "seed": seed}
    with RunArtifacts(output, REPO_ROOT, settings, run_kind="composition_error_analysis", alignment=alignment,
                      analysis_definition=DEFINITION) as run:
        levels = {name: level_table(rows, name) for name in ["entity_pos", *feature_names]}
        models = {v: firth_model(rows[v], predictors, samples=bootstrap_samples, seed=seed) for v in rows}
        fragility = defaultdict(int)
        for row in rows["composed"]:
            fragility[row["episode"]] += row["failed"]
        run.write_json("analysis.json", _clean({"definition": DEFINITION, "conditions": sorted(chosen),
                                                "levels": {k: {str(l): v for l, v in t.items()} for k, t in levels.items()},
                                                "models": models}))
        with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            names = list(next(iter(features.values())))
            writer.writerow(["episode_id", "composed_failures", "conditions", "margin_composed", "margin_chain", *names])
            for episode in sorted(features, key=lambda e: -fragility[e]):
                mg = margins[episode]
                writer.writerow([episode, fragility[episode], len(chosen), round(mg["composed"], 3),
                                 round(min(mg["a"], mg["b"]), 3), *[features[episode][k] for k in names]])
        counts = defaultdict(int)
        for episode in features:
            counts[fragility[episode]] += 1
        lines = ["# Composition error analysis (exploratory)", "", "Status: complete.",
                 f"Conditions pooled: {len(chosen)} (retained {list(retained)}); split {split}; "
                 f"composed failures {models['composed']['failures']}/{models['composed']['rows']}, "
                 f"staged {models['staged']['failures']}/{models['staged']['rows']}.", "",
                 "Firth log-odds per SD (condition fixed effects; source-group bootstrap 95%):", "",
                 "| Predictor | Composed [CI] | Staged chain [CI] |", "|---|---|---|"]
        for name in predictors:
            c, s = models["composed"]["coefficients"][name], models["staged"]["coefficients"][name]
            lines.append(f"| {name} | {c['log_odds_per_sd']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] | "
                         f"{s['log_odds_per_sd']:+.2f} [{s['ci_low']:+.2f}, {s['ci_high']:+.2f}] |")
        lines += ["", "Episodes by number of conditions breaking composed: "
                  + ", ".join(f"{k}: {counts[k]}" for k in sorted(counts)),
                  "Per-level failure rates: analysis.json; per-episode features: episodes.csv.",
                  "Hypothesis generation only; re-test chosen features on a held-out split."]
        run.complete(lines[:40], condition_count=len(chosen))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--margins", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="records.jsonl used by the screen")
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--retained", type=float, nargs="+", default=[0.5, 0.4])
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    output = run_analysis(args.screen, args.margins, args.dataset, args.experiment_name, args.results_root,
                          retained=tuple(args.retained), bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
