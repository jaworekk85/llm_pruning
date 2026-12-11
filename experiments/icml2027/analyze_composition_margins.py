"""Margin-matched and margin-adjusted composed damage for a finished screen (CPU only).

Joins dense margins (``compute_composition_margins.py``) with a screen's
``decisions.csv`` on the same dataset, model, split and prompt policy. For each
pruned condition it compares composed episodes (dense composed margin) with the
staged chain (weaker link: min of dense A and B margins), on reference cases.
Bin edges come from ``--edges-from`` (a frozen earlier analysis) or are derived
from these margins, which is exploratory and labelled as such.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from llm_pruning.margin_analysis import (cluster_bootstrap, margin_adjusted_effect, margin_matched_contrast,
                                         quantile_edges)
from llm_pruning.run_artifacts import RunArtifacts

ANALYSIS_DEFINITION = ("Target: composed (dense composed margin). Reference: staged chain (min dense A/B margin). "
                       "Damage = dense correct - pruned correct, reference cases, source-group bootstrap.")


def _manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"Run is not complete: {directory}")
    return manifest


def check_alignment(margins_dir, screen_dir):
    m, s = _manifest(margins_dir), _manifest(screen_dir)
    checks = {"dataset_sha256": (m["dataset"]["sha256"], s["dataset"]["sha256"]),
              "model": (m["model"]["identifier"], s["model"]["identifier"]),
              "resolved_revision": (m["model"].get("resolved_revision"), s["model"].get("resolved_revision")),
              "split": (m["config"]["split"], s["config"]["split"]),
              "prompt_policy": (m["config"]["prompt_policy"], s["config"]["prompt_policy"])}
    bad = [k for k, (a, b) in checks.items() if a != b]
    if bad:
        raise ValueError(f"Margins and screen differ in: {', '.join(bad)}")
    return {k: a for k, (a, _) in checks.items()}


def load_margins(margins_dir):
    episodes = {}
    with (margins_dir / "margins.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            episodes.setdefault(row["episode_id"], {"cluster": row["source_group_id"]})[row["variant"]] = float(row["margin"])
    if any(not {"a", "b", "composed"} <= set(e) for e in episodes.values()):
        raise ValueError("Each episode needs a, b and composed margins")
    return episodes


def load_decisions(screen_dir):
    conditions, dense = {}, None
    with (screen_dir / "decisions.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("case_role", "reference") != "reference" or row["variant"] not in ("composed", "staged"):
                continue
            correct = 1 if row["correct"] == "True" else 0
            key = (row["episode_id"], row["variant"])
            if float(row["retained_fraction"]) == 1.0 and not row.get("bits"):
                dense = dense or row["condition"]
                if row["condition"] == dense:
                    conditions.setdefault("__dense__", {})[key] = correct
            else:
                conditions.setdefault(row["condition"], {})[key] = correct
    if "__dense__" not in conditions:
        raise ValueError("Screen has no dense (retained_fraction=1.0, unquantized) condition")
    return conditions.pop("__dense__"), conditions


def analysis_rows(margins, dense, pruned):
    rows = []
    for episode, values in sorted(margins.items()):
        for variant, margin, is_target in (("composed", values["composed"], True),
                                           ("staged", min(values["a"], values["b"]), False)):
            key = (episode, variant)
            if key not in dense or key not in pruned:
                raise ValueError(f"Missing decision for {key}; margins and screen cohorts differ")
            rows.append({"cluster": values["cluster"], "margin": margin, "is_target": is_target,
                         "dense_correct": dense[key], "pruned_correct": pruned[key]})
    return rows


def _clean(value):
    """JSON-safe copy: non-finite floats become null (undefined estimates stay explicit)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _fmt(x):
    return "n/a" if x is None or not math.isfinite(x) else f"{x:+.3f}"


def run_analysis(margins_dir, screen_dir, experiment_name, results_root=REPO_ROOT / "results", *,
                 n_bins=5, edges_from=None, bootstrap_samples=1000, seed=2027, confidence=0.95):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", experiment_name or ""):
        raise ValueError("experiment_name must be a simple directory name")
    output = results_root / experiment_name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    alignment = check_alignment(margins_dir, screen_dir)
    margins = load_margins(margins_dir)
    dense, conditions = load_decisions(screen_dir)
    if not conditions:
        raise ValueError("Screen has no pruned condition; run the grid before this analysis")
    if edges_from is not None:
        edges = json.loads(Path(edges_from).read_text(encoding="utf-8"))["edges"]
        edge_source = f"frozen: {edges_from}"
    else:
        pooled = [v["composed"] for v in margins.values()] + [min(v["a"], v["b"]) for v in margins.values()]
        edges = quantile_edges(pooled, n_bins)
        edge_source = "derived from these margins (exploratory; freeze before confirmation)"
    settings = {"margins_dir": str(margins_dir), "screen_dir": str(screen_dir), "n_bins": n_bins,
                "edges_from": str(edges_from) if edges_from else None, "bootstrap_samples": bootstrap_samples,
                "seed": seed, "confidence": confidence}
    with RunArtifacts(output, REPO_ROOT, settings, run_kind="composition_margin_analysis",
                      alignment=alignment, analysis_definition=ANALYSIS_DEFINITION) as run:
        results = {}
        for condition, pruned in sorted(conditions.items()):
            rows = analysis_rows(margins, dense, pruned)
            matched = margin_matched_contrast(rows, edges)
            boot = dict(samples=bootstrap_samples, seed=seed, confidence=confidence)
            results[condition] = {
                "raw_difference": cluster_bootstrap(rows, lambda r: margin_matched_contrast(r, [])["raw_difference"], **boot),
                "margin_matched": {**matched, "interval": cluster_bootstrap(
                    rows, lambda r: margin_matched_contrast(r, edges)["estimate"], **boot)},
                "margin_adjusted": {**margin_adjusted_effect(rows), "interval": cluster_bootstrap(
                    rows, lambda r: margin_adjusted_effect(r)["coefficient"], **boot)},
                "episode_count": len(rows) // 2}
        run.write_json("analysis.json", _clean({"edges": edges, "edge_source": edge_source,
                                                "definition": ANALYSIS_DEFINITION, "conditions": results}))
        lines = ["# Composition margin analysis", "", "Status: complete.",
                 f"Episodes: {len(margins)} reference; conditions: {len(results)}; edges: {edge_source}.",
                 "Raw and matched: composed minus staged-chain damage. Adjusted: composed log-odds of failure",
                 "beyond dense margin among dense-correct cases (Firth logistic; sparse_events = <5 failures in a group,",
                 "read as weak). Exploratory percentile intervals, unadjusted.", "",
                 "| Condition | Raw [CI] | Matched [CI] | Matched mass | Adjusted log-odds [CI] | Fails comp/chain |", "|---|---|---|---|---|---|"]
        for condition, r in list(results.items())[:24]:
            raw, mm, ma = r["raw_difference"], r["margin_matched"], r["margin_adjusted"]
            lines.append(f"| {condition} | {_fmt(raw['estimate'])} [{_fmt(raw['ci_low'])}, {_fmt(raw['ci_high'])}] | "
                         f"{_fmt(mm['estimate'])} [{_fmt(mm['interval']['ci_low'])}, {_fmt(mm['interval']['ci_high'])}] | "
                         f"{mm['matched_target_fraction']:.2f} | {_fmt(ma['coefficient'])} "
                         f"[{_fmt(ma['interval']['ci_low'])}, {_fmt(ma['interval']['ci_high'])}] ({ma['status']}) | "
                         f"{ma.get('target_failures', '-')}/{ma.get('reference_failures', '-')} |")
        if len(results) > 24:
            lines.append(f"... {len(results) - 24} more conditions in analysis.json.")
        lines += ["", "If matched/adjusted effects vanish while raw is positive, report a margin effect.",
                  "Low matched mass means margins barely overlap; the contrast is then not identifiable."]
        run.complete(lines[:40], condition_count=len(results))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--margins", type=Path, required=True, help="compute_composition_margins.py result dir")
    parser.add_argument("--screen", type=Path, required=True, help="run_composition_screen.py result dir")
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--n-bins", type=int, default=5)
    parser.add_argument("--edges-from", type=Path, help="analysis.json whose frozen edges to reuse")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    output = run_analysis(args.margins, args.screen, args.experiment_name, args.results_root, n_bins=args.n_bins,
                          edges_from=args.edges_from, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
