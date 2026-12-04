"""Signal-detection reanalysis of a binding compression screen (no model; reads decisions.csv).

Accuracy contrasts mix sensitivity with a shift towards "yes". Per condition, this
reports d' and criterion c for yes/no probe pairs in the same scenes:

* binding: signal = true conjunction, noise = lure (both features present, unbound);
* constituent: signal = shape/colour present, noise = shape/colour absent.

Changes from dense (compressed minus dense) and the binding-minus-constituent d' change
get source-scene bootstrap intervals. Constituents are near ceiling, where corrected d'
is capped: their change is a weak reference. Exploratory, same split as the screen.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from llm_pruning.margin_analysis import cluster_bootstrap
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.signal_detection import scores_from_correct

FAMILIES = {"binding": ({"conjunction_true"}, {"conjunction_lure"}),
            "constituent": ({"shape_present", "color_present"}, {"shape_absent", "color_absent"})}


def pair_rows(decisions, condition):
    """Rows in the margin-analysis shape (cluster = source scene) plus family and role."""
    dense = {r["id"]: int(r["correct"]) for r in decisions if r["condition"] == "dense"}
    rows = []
    for r in decisions:
        if r["condition"] != condition:
            continue
        for family, (signal, noise) in FAMILIES.items():
            if r["variant"] in signal | noise:
                rows.append({"cluster": r["source_group_id"], "margin": 0.0, "is_target": r["variant"] in signal,
                             "family": family, "dense_correct": dense[r["id"]], "pruned_correct": int(r["correct"])})
    return rows


def change(rows, family, key):
    chosen = [r for r in rows if r["family"] == family]
    signal = [r for r in chosen if r["is_target"]]
    noise = [r for r in chosen if not r["is_target"]]
    if not signal or not noise:
        return float("nan")
    before = scores_from_correct([r["dense_correct"] for r in signal], [r["dense_correct"] for r in noise])
    after = scores_from_correct([r["pruned_correct"] for r in signal], [r["pruned_correct"] for r in noise])
    return after[key] - before[key]


def analyse(decisions, *, samples=1000, seed=2027):
    out = {}
    for condition in dict.fromkeys(r["condition"] for r in decisions):
        if condition == "dense":
            continue
        rows = pair_rows(decisions, condition)
        entry = {}
        for family in FAMILIES:
            chosen = [r for r in rows if r["family"] == family]
            sig = [r for r in chosen if r["is_target"]]
            noi = [r for r in chosen if not r["is_target"]]
            entry[family] = {
                "dense": scores_from_correct([r["dense_correct"] for r in sig], [r["dense_correct"] for r in noi]),
                "compressed": scores_from_correct([r["pruned_correct"] for r in sig], [r["pruned_correct"] for r in noi]),
                "d_prime_change": cluster_bootstrap(rows, lambda x, f=family: change(x, f, "d_prime"), samples=samples, seed=seed),
                "criterion_change": cluster_bootstrap(rows, lambda x, f=family: change(x, f, "criterion"), samples=samples, seed=seed)}
        entry["binding_minus_constituent_d_prime_change"] = cluster_bootstrap(
            rows, lambda x: change(x, "binding", "d_prime") - change(x, "constituent", "d_prime"), samples=samples, seed=seed)
        out[condition] = entry
    return out


def _ci(e):
    f = lambda v: "n/a" if v is None or not math.isfinite(v) else f"{v:+.2f}"
    return f"{f(e['estimate'])} [{f(e['ci_low'])}, {f(e['ci_high'])}]"


def run(screen_dir, results_root=REPO_ROOT / "results", samples=1000, seed=2027):
    screen_dir = Path(screen_dir)
    output = Path(results_root) / f"{screen_dir.name}_sdt"
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    source = json.loads((screen_dir / "manifest.json").read_text(encoding="utf-8"))
    if source.get("status") != "complete":
        raise ValueError("Screen run is not complete")
    with (screen_dir / "decisions.csv").open(encoding="utf-8") as handle:
        decisions = list(csv.DictReader(handle))
    config = {"screen_dir": str(screen_dir), "bootstrap_samples": samples, "seed": seed}
    with RunArtifacts(output, REPO_ROOT, config, run_kind="binding_sdt_reanalysis",
                      source={"screen": screen_dir.name, "decisions": file_fingerprint(screen_dir / "decisions.csv"),
                              "screen_git": source.get("git")},
                      measurement_definitions={"d_prime": "log-linear corrected z(H) - z(F)",
                                               "criterion": "-(z(H) + z(F)) / 2; negative = liberal (more yes)"}) as run:
        results = analyse(decisions, samples=samples, seed=seed)
        run.write_json("sdt.json", results)
        lines = ["# Binding signal-detection reanalysis (exploratory)", "", "Status: complete.",
                 f"Source screen: {screen_dir.name}. Scene bootstrap, {samples} samples.", "",
                 "| Condition | Family | d' dense->comp | c dense->comp | d' change [CI] | c change [CI] |", "|---|---|---|---|---|---|"]
        for condition, entry in results.items():
            for family in FAMILIES:
                e = entry[family]
                lines.append(f"| {condition} | {family} | {e['dense']['d_prime']:.2f}->{e['compressed']['d_prime']:.2f} | "
                             f"{e['dense']['criterion']:+.2f}->{e['compressed']['criterion']:+.2f} | "
                             f"{_ci(e['d_prime_change'])} | {_ci(e['criterion_change'])} |")
        lines += ["", "Binding minus constituent d' change (negative = binding sensitivity lost more):"]
        lines += [f"- {c}: {_ci(e['binding_minus_constituent_d_prime_change'])}" for c, e in results.items()]
        lines += ["", "Constituent d' is ceiling-capped (log-linear correction); treat its change as a weak reference."]
        run.complete(lines[:40], conditions=list(results))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, nargs="+", required=True, help="Completed screen result directories")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    for screen in args.screen:
        output = run(screen, args.results_root, args.bootstrap_samples, args.seed)
        print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
