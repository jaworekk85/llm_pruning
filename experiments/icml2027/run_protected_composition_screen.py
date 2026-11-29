"""Validation screen: plain vs component-protected vs matched random-protected Wanda.

Takes a discovery-only ``selection.json`` from probe_composition_components.py,
checks its provenance against the config, and evaluates linked A/B/composed/
oracle/staged episodes for every protection condition at each budget. Exploratory:
test-split confirmation for protected screens is not implemented and is refused.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

import torch

from experiments.icml2027.composition_config import CompositionConfig
from experiments.icml2027.composition_controls import reference_rows
from experiments.icml2027.run_composition_screen import evaluate_episodes, make_calibration, preflight
from llm_pruning.components import ComponentRegistry
from llm_pruning.composition_analysis import paired_composition_summary
from llm_pruning.models import load_model
from llm_pruning.protected_pruning import SHARED_KV_POLICIES, protection_conditions, run_protection_conditions
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.short_answers import short_answer_protocol


SUMMARY_CONTRASTS = ("composed_accuracy_damage", "composed_minus_staged_damage")


def load_selection(path, config):
    """Read a completed discovery selection and verify dataset/model provenance."""
    path = Path(path)
    selection = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("run_kind") != "composition_component_answer_probes":
        raise ValueError("Selection must come from a completed component answer-probe run")
    if selection.get("chosen_on_split") != "discovery" or manifest.get("selection_split") != "discovery":
        raise ValueError("Protected components must be chosen on discovery only")
    if manifest["dataset"]["sha256"] != file_fingerprint(config.dataset_path)["sha256"]:
        raise ValueError("Selection dataset differs from the screen dataset")
    model = manifest["model"]
    if model["identifier"] != config.model_name or model["requested_revision"] != config.revision:
        raise ValueError("Selection model/revision differs from the screen model")
    components = selection.get("components")
    if not isinstance(components, list) or not components or len(set(components)) != len(components):
        raise ValueError("Selection must contain unique components")
    if type(selection.get("mlp_group_size")) is not int or selection["mlp_group_size"] < 1:
        raise ValueError("Selection must record its mlp_group_size")
    return selection, file_fingerprint(path)


def validate_screen(config, *, repeats, strategies, shared_kv):
    if config.split != "validation":
        raise ValueError("Protected screens run on validation; test confirmation is not implemented")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if shared_kv not in SHARED_KV_POLICIES:
        raise ValueError(f"shared_kv must be one of {sorted(SHARED_KV_POLICIES)}")
    if not strategies or len(set(strategies)) != len(strategies):
        raise ValueError("Provide unique control strategies")
    if not [b for b in config.retained_fractions if b < 1]:
        raise ValueError("Configure at least one retained fraction below 1")
    return preflight(config)


def _point(summary, name):
    return summary["paired"][name]["estimate"]


def run_screen(config, selection_path, results_root=REPO_ROOT / "results", *, repeats=3,
               strategies=("random", "layer_cost_matched"), shared_kv="protect"):
    output = results_root / config.experiment_name
    if output.exists():
        raise FileExistsError(f"Results already exist: {output}; use a new experiment_name")
    episodes, discovery = validate_screen(config, repeats=repeats, strategies=strategies, shared_kv=shared_kv)
    selection, selection_file = load_selection(selection_path, config)
    if not config.fixture_run and config.revision is None:
        raise ValueError("Pin an immutable model revision before a pretrained research run")
    settings = {**config.to_dict(), "selection_path": str(selection_path), "repeats": repeats,
                "strategies": list(strategies), "shared_kv": shared_kv}
    with RunArtifacts(output, REPO_ROOT, settings, run_kind="protected_composition_screen",
                      dataset=file_fingerprint(config.dataset_path), selection=selection_file,
                      pruner="wanda_sequential_protected_v1", fixture_run=config.fixture_run,
                      model={"identifier": config.model_name, "requested_revision": config.revision}) as run:
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        loaded = load_model(config.model_name, device=config.device, dtype=config.dtype,
                            revision=config.revision, local_files_only=config.local_files_only)
        registry = ComponentRegistry(loaded.model, mlp_group_size=selection["mlp_group_size"])
        run.manifest["model"].update(resolved_revision=getattr(loaded.model.config, "_commit_hash", None),
                                     device=str(loaded.device), dtype=str(loaded.model.dtype))
        run.manifest["prompt_protocol"] = short_answer_protocol(loaded.tokenizer, config.prompt_policy)
        run.write_json("manifest.json", run.manifest)
        plan = protection_conditions(registry, selection["components"], seed=config.seed, repeats=repeats,
                                     strategies=strategies, shared_kv=shared_kv)
        run.write_json("protection_conditions.json", plan)
        calibration = {(mode, seed): make_calibration(loaded, discovery, config, mode, seed)
                       for mode in config.calibration_modes for seed in config.calibration_seeds}
        dense = evaluate_episodes(loaded, episodes, config)
        stats = {"seed": config.seed, "bootstrap_samples": config.bootstrap_samples, "confidence": config.confidence}
        metrics = []
        with (output / "decisions.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["condition", "calibration_mode", "calibration_seed",
                                                        "retained_fraction", *dense[0].keys()])
            writer.writeheader()
            writer.writerows({"condition": "dense", "calibration_mode": None, "calibration_seed": None,
                              "retained_fraction": 1.0, **row} for row in dense)
            for mode in config.calibration_modes:
                for seed in config.calibration_seeds:
                    batches, ledger = calibration[(mode, seed)]
                    run.write_json(f"calibration_{mode}_{seed}.json", ledger)
                    for budget in sorted((b for b in config.retained_fractions if b < 1), reverse=True):
                        rows = {}

                        def evaluate(name):
                            rows[name] = evaluate_episodes(loaded, episodes, config)
                            return None

                        results = run_protection_conditions(registry, plan["conditions"], batches, 1 - budget,
                                                            evaluate, shared_kv=shared_kv)
                        unprotected = reference_rows(rows["unprotected"])
                        for item in results:
                            item.pop("result")
                            name = item["condition"]
                            current = reference_rows(rows[name])
                            item.update(calibration_mode=mode, calibration_seed=seed, retained_fraction=budget,
                                        vs_dense=paired_composition_summary(reference_rows(dense), current, **stats))
                            if name != "unprotected":
                                # Negative damage here means protection preserved accuracy vs plain Wanda.
                                item["vs_unprotected"] = paired_composition_summary(unprotected, current, **stats)
                            metrics.append(item)
                            writer.writerows({"condition": name, "calibration_mode": mode, "calibration_seed": seed,
                                              "retained_fraction": budget, **row} for row in rows[name])
        run.write_json("metrics.json", metrics)
        lines = ["# Protected composition screen", "", "Status: complete.",
                 f"Split: validation; episodes: {len(episodes)}; selection: {len(selection['components'])} "
                 f"discovery components; shared_kv={shared_kv}.",
                 f"Conditions per budget: {len(plan['conditions'])} (unprotected, selected, {repeats} per control).",
                 "Point estimates on reference cases, mean over calibration seeds: composed damage / Z vs dense.",
                 "| mode | retained | unprotected | selected | controls (mean) |", "|---|---|---|---|---|"]
        for mode in config.calibration_modes:
            for budget in sorted((b for b in config.retained_fractions if b < 1), reverse=True):
                cell = {}
                for group, test in (("unprotected", lambda n: n == "unprotected"), ("selected", lambda n: n == "selected"),
                                    ("controls", lambda n: n not in {"unprotected", "selected"})):
                    items = [m for m in metrics if m["calibration_mode"] == mode and m["retained_fraction"] == budget
                             and test(m["condition"])]
                    damage = sum(_point(m["vs_dense"], SUMMARY_CONTRASTS[0]) for m in items) / len(items)
                    z = sum(_point(m["vs_dense"], SUMMARY_CONTRASTS[1]) for m in items) / len(items)
                    cell[group] = f"{damage:.3f} / {z:.3f}"
                lines.append(f"| {mode} | {budget:.3g} | {cell['unprotected']} | {cell['selected']} | {cell['controls']} |")
        lines += ["", "metrics.json: per-condition vs_dense and vs_unprotected paired summaries with pointwise intervals.",
                  "Exploratory only: same validation episodes for all conditions; no multiplicity control or test claim.",
                  "Protection helps only if selected beats matched controls, not just unprotected Wanda.",
                  "Dense zeros only; no memory or speed claim."]
        run.complete(lines[:40], condition_count=len(metrics), evaluation_episode_count=len(episodes))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Composition config (split=validation).")
    parser.add_argument("--selection", type=Path, help="selection.json from probe_composition_components.py.")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--repeats", type=int, default=3, help="Random protections per control strategy.")
    parser.add_argument("--strategies", nargs="+", default=["random", "layer_cost_matched"],
                        choices=["random", "layer_matched", "cost_matched", "layer_cost_matched"])
    parser.add_argument("--shared-kv", choices=sorted(SHARED_KV_POLICIES), default="protect")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = CompositionConfig.load(args.config)
    if args.validate_only:
        episodes, _ = validate_screen(config, repeats=args.repeats, strategies=tuple(args.strategies),
                                      shared_kv=args.shared_kv)
        message = f"Valid: {len(episodes)} validation episodes"
        if args.selection:
            selection, _ = load_selection(args.selection, config)
            message += f"; selection of {len(selection['components'])} discovery components matches"
        print(message + "; no model loaded.")
        return
    if args.selection is None:
        parser.error("--selection is required unless --validate-only")
    output = run_screen(config, args.selection, args.results_root, repeats=args.repeats,
                        strategies=tuple(args.strategies), shared_kv=args.shared_kv)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
