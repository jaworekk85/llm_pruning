"""Pre-registered confirmation analysis of composition claims (CPU).

Reads a frozen plan (JSON) that lists one-sided claims, each pooled over mask seeds with
source groups resampled jointly (``llm_pruning.confirmation``), and applies Holm control
to the primary family. Claim kinds:

* ``matched_extra_damage``: margin-matched composed minus staged-chain damage (dense minus
  compressed correctness), bins from a frozen validation ``analysis.json``; one stratum per
  listed screen condition.
* ``patch_gain``: in back-patching runs, compressed-model correctness of ``variant`` under
  ``patch`` minus under ``baseline`` (paired per record); one stratum per run directory.

Secondary claims are reported with the same statistics but outside the Holm family.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from experiments.icml2027.analyze_composition_margins import (analysis_rows, check_alignment, load_decisions,
                                                              load_margins)
from llm_pruning.confirmation import holm, lower_bound, one_sided_bootstrap
from llm_pruning.margin_analysis import margin_matched_contrast
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint

KINDS = ("matched_extra_damage", "patch_gain")


def _path(value, root):
    path = Path(value)
    return path if path.is_absolute() else root / path


def matched_rows(claim, root):
    margins_dir, screen_dir = _path(claim["margins"], root), _path(claim["screen"], root)
    check_alignment(margins_dir, screen_dir)
    margins = load_margins(margins_dir)
    dense, conditions = load_decisions(screen_dir)
    missing = [c for c in claim["conditions"] if c not in conditions]
    if missing:
        raise ValueError(f"{claim['id']}: conditions not in screen: {missing}")
    edges = json.loads(_path(claim["edges_from"], root).read_text(encoding="utf-8"))["edges"]
    rows = [{**row, "stratum": condition} for condition in claim["conditions"]
            for row in analysis_rows(margins, dense, conditions[condition])]
    return rows, lambda group: margin_matched_contrast(group, edges)["estimate"]


def patch_rows(claim, root):
    rows = []
    for run_dir in claim["runs"]:
        values = {}
        with (_path(run_dir, root) / "episodes.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if (row["model_state"] == claim.get("model_state", "pruned") and row["variant"] == claim["variant"]
                        and row["patch"] in (claim["patch"], claim["baseline"])):
                    values.setdefault(row["record_id"], {"cluster": row["source_group_id"]})[row["patch"]] = (
                        row["correct"] == "True")
        incomplete = [k for k, v in values.items() if claim["patch"] not in v or claim["baseline"] not in v]
        if not values or incomplete:
            raise ValueError(f"{claim['id']}: {run_dir} lacks paired '{claim['patch']}'/'{claim['baseline']}' rows")
        rows += [{"cluster": v["cluster"], "stratum": run_dir, "x": int(v[claim["patch"]]) - int(v[claim["baseline"]])}
                 for v in values.values()]
    return rows, lambda group: sum(r["x"] for r in group) / len(group)


def evaluate(claim, root, samples, seed):
    if claim.get("kind") not in KINDS or not re.fullmatch(r"[A-Za-z0-9_.-]+", str(claim.get("id", ""))):
        raise ValueError(f"Bad claim: {claim.get('id')}")
    rows, statistic = (matched_rows if claim["kind"] == "matched_extra_damage" else patch_rows)(claim, root)
    result = one_sided_bootstrap(rows, statistic, samples=samples, seed=seed)
    return result


def run_confirmation(plan_path, experiment_name, results_root=REPO_ROOT / "results", data_root=REPO_ROOT):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", experiment_name or ""):
        raise ValueError("experiment_name must be a simple directory name")
    output = results_root / experiment_name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    alpha, samples, seed = plan["alpha"], plan["bootstrap_samples"], plan["seed"]
    primary, secondary = plan["primary"], plan.get("secondary", [])
    ids = [c["id"] for c in primary + secondary]
    if not primary or len(set(ids)) != len(ids):
        raise ValueError("Plan needs a nonempty primary family and unique claim ids")
    settings = {"plan": str(plan_path), "plan_fingerprint": file_fingerprint(Path(plan_path)), "seed": seed}
    with RunArtifacts(output, REPO_ROOT, settings, run_kind="composition_confirmation") as run:
        results = {}
        for index, claim in enumerate(primary + secondary):
            out = evaluate(claim, data_root, samples, seed + index)
            draws = out.pop("draws")
            results[claim["id"]] = {**out, "kind": claim["kind"], "family": "primary" if claim in primary else
                                    "secondary", "one_sided_lower_bound_at_alpha": lower_bound(draws, alpha)}
        for claim, (adjusted, reject) in zip(primary, holm([results[c["id"]]["p_value"] for c in primary], alpha)):
            results[claim["id"]].update(holm_adjusted_p=adjusted, confirmed=bool(reject))
        run.write_json("confirmation.json", {"alpha": alpha, "bootstrap_samples": samples, "claims": results})
        lines = ["# Composition confirmation (pre-registered)", "", "Status: complete.",
                 f"Plan: {plan_path}; alpha {alpha} familywise (Holm, one-sided); {samples} cluster-bootstrap draws.",
                 "", "| Claim | Family | Estimate | Lower bound | p | Holm p | Confirmed |", "|---|---|---|---|---|---|---|"]
        for claim_id, r in list(results.items())[:28]:
            lines.append(f"| {claim_id} | {r['family']} | {r['estimate']:+.3f} | {r['one_sided_lower_bound_at_alpha']:+.3f}"
                         f" | {r['p_value']:.4f} | {r.get('holm_adjusted_p', float('nan')):.4f} | "
                         f"{'yes' if r.get('confirmed') else ('-' if r['family'] == 'secondary' else 'no')} |")
        run.complete(lines[:40], claim_count=len(results))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()
    output = run_confirmation(args.plan, args.experiment_name, args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
