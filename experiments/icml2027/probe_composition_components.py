"""Discovery-only single-component answer-loss probes on linked composition tasks.

Writes a ranking and a top-k selection for component-protected pruning. Never
reads validation/test episodes for selection; validate-only never loads a model.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

import torch

from experiments.icml2027.composition_config import CompositionConfig
from experiments.icml2027.run_composition_screen import preflight as screen_preflight
from llm_pruning.answer_probes import (EFFECT_DEFINITION, AnswerExample, probe_answer_components,
                                       rank_component_effects, select_top_components)
from llm_pruning.components import ComponentId, ComponentRegistry
from llm_pruning.linked_tasks import STATIC_VARIANTS
from llm_pruning.models import load_model
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.short_answers import format_short_prompt, is_plain_policy, short_answer_protocol


GRANULARITIES = {"attention_head": ("attention_head",), "mlp_group": ("mlp_group",),
                 "both": ("attention_head", "mlp_group")}


def discovery_records(config, *, labels, max_source_groups):
    """Reference discovery episodes, whole source groups, seeded group cap."""
    if not labels or len(set(labels)) != len(labels) or set(labels) - set(STATIC_VARIANTS):
        raise ValueError(f"Labels must be unique variants from {STATIC_VARIANTS}")
    if max_source_groups is not None and (type(max_source_groups) is not int or max_source_groups < 1):
        raise ValueError("max_source_groups must be a positive integer or None")
    _, discovery = screen_preflight(config)
    episodes = {key: e for key, e in discovery.items()
                if e["a"].metadata.get("case_role", "reference") == "reference"}
    groups = sorted({e["a"].metadata["source_group_id"] for e in episodes.values()})
    if max_source_groups is not None:
        random.Random(config.seed).shuffle(groups)
        groups = sorted(groups[:max_source_groups])
    keep = set(groups)
    records = [e[label] for _, e in sorted(episodes.items())
               if e["a"].metadata["source_group_id"] in keep for label in labels]
    if not records or any(r.split != "discovery" for r in records):
        raise ValueError("Probe selection requires discovery reference records")
    return records, groups


def answer_examples(records, tokenizer, policy):
    prefix = " " if is_plain_policy(policy) else ""
    return [AnswerExample(r.id, format_short_prompt(r.prompt, tokenizer, policy), prefix + r.target.strip(),
                          r.metadata["variant"], r.metadata["source_group_id"]) for r in records]


def run_probes(config, experiment_name, results_root=REPO_ROOT / "results", *, granularity="attention_head",
               components=None, mlp_group_size=128, max_source_groups=16, target_labels=("composed",),
               reference_labels=("a", "b"), reference_aggregate="max", top_k=8):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", experiment_name or ""):
        raise ValueError("experiment_name must be a simple directory name")
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {sorted(GRANULARITIES)}")
    output = results_root / experiment_name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    labels = (*target_labels, *reference_labels)
    records, groups = discovery_records(config, labels=labels, max_source_groups=max_source_groups)
    if not config.fixture_run and config.revision is None:
        raise ValueError("Pin an immutable model revision before a pretrained research run")
    if components is not None and (not components or len(set(components)) != len(components) or any(
            ComponentId.parse(c).kind not in GRANULARITIES[granularity] for c in components)):
        raise ValueError("Use unique component IDs of the requested granularity")
    settings = {**config.to_dict(), "probe_experiment_name": experiment_name, "granularity": granularity,
                "components": components, "mlp_group_size": mlp_group_size, "max_source_groups": max_source_groups,
                "target_labels": list(target_labels), "reference_labels": list(reference_labels),
                "reference_aggregate": reference_aggregate, "top_k": top_k}
    with RunArtifacts(output, REPO_ROOT, settings, run_kind="composition_component_answer_probes",
                      dataset=file_fingerprint(config.dataset_path), selection_split="discovery",
                      model={"identifier": config.model_name, "requested_revision": config.revision},
                      intervention_method="zero_component_projection_inputs",
                      measurement_definitions={"effect": EFFECT_DEFINITION}, fixture_run=config.fixture_run) as run:
        run.write_json("probe_records.json", [{"record_id": r.id, "variant": r.metadata["variant"],
                                               "source_group_id": r.metadata["source_group_id"]} for r in records])
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        loaded = load_model(config.model_name, device=config.device, dtype=config.dtype,
                            revision=config.revision, local_files_only=config.local_files_only)
        registry = ComponentRegistry(loaded.model, mlp_group_size=mlp_group_size)
        protocol = short_answer_protocol(loaded.tokenizer, config.prompt_policy)
        run.manifest["model"].update(resolved_revision=getattr(loaded.model.config, "_commit_hash", None),
                                     device=str(loaded.device), dtype=str(loaded.model.dtype),
                                     model_type=registry.model_type)
        run.manifest["prompt_protocol"] = protocol
        run.write_json("manifest.json", run.manifest)
        run.write_json("component_inventory.json", registry.to_dict())
        selected = components if components is not None else [
            str(s.component_id) for s in registry.components if s.component_id.kind in GRANULARITIES[granularity]]
        examples = answer_examples(records, loaded.tokenizer, config.prompt_policy)
        baseline, deltas = probe_answer_components(loaded, registry, examples, selected,
                                                   add_special_tokens=protocol["add_special_tokens"],
                                                   batch_size=config.batch_size)
        ranking = rank_component_effects(examples, deltas, target_labels=target_labels,
                                         reference_labels=reference_labels, reference_aggregate=reference_aggregate)
        chosen = select_top_components(ranking, top_k)
        with (output / "effects.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["component", "record_id", "variant", "source_group_id",
                                                        "baseline_nll", "delta_nll"])
            writer.writeheader()
            for component, values in deltas.items():
                writer.writerows({"component": component, "record_id": e.id, "variant": e.label,
                                  "source_group_id": e.cluster, "baseline_nll": base, "delta_nll": value}
                                 for e, base, value in zip(examples, baseline, values, strict=True))
        run.write_json("ranking.json", ranking)
        run.write_json("selection.json", {
            "components": chosen, "chosen_on_split": "discovery", "source_group_count": len(groups),
            "source_groups": groups, "granularity": granularity, "mlp_group_size": mlp_group_size,
            "target_labels": list(target_labels), "reference_labels": list(reference_labels),
            "reference_aggregate": reference_aggregate, "reference_weight": 1.0, "top_k": top_k,
            "scores": {row["component"]: row["score"] for row in ranking[:len(chosen)]},
            "effect_definition": EFFECT_DEFINITION})
        positive = sum(row["score"] > 0 for row in ranking)
        run.complete([
            "# Composition component answer probes", "", "Status: complete.",
            f"Split: discovery only; source groups: {len(groups)}; records: {len(examples)}.",
            f"Granularity: {granularity}; probed components: {len(selected)}; positive scores: {positive}.",
            f"Score: mean {'/'.join(target_labels)} effect minus {reference_aggregate} of "
            f"{'/'.join(reference_labels) or 'none'} effects (summed answer NLL, nats).",
            f"Selected top {len(chosen)}: {', '.join(chosen[:8])}{' ...' if len(chosen) > 8 else ''}.",
            "Files: effects.csv (per record), ranking.json, selection.json (feed to protection_conditions).",
            "Single-component, teacher-forced effects on an intact model; not generation accuracy.",
            "Selection is exploratory; evaluate protection on validation against matched random controls.",
        ], record_count=len(examples), probed_component_count=len(selected))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Composition config (model, data, policy, batch).")
    parser.add_argument("--experiment-name", required=True, help="Fresh results directory name.")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--granularity", choices=sorted(GRANULARITIES), default="attention_head")
    parser.add_argument("--components", nargs="+", help="Explicit subset; default probes every component (slow).")
    parser.add_argument("--mlp-group-size", type=int, default=128)
    parser.add_argument("--max-source-groups", type=int, default=16, help="Seeded cap on discovery source groups.")
    parser.add_argument("--target-labels", nargs="+", default=["composed"])
    parser.add_argument("--reference-labels", nargs="*", default=["a", "b"])
    parser.add_argument("--reference-aggregate", choices=["max", "mean"], default="max")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = CompositionConfig.load(args.config)
    if args.validate_only:
        records, groups = discovery_records(config, labels=(*args.target_labels, *args.reference_labels),
                                            max_source_groups=args.max_source_groups)
        print(f"Valid: {len(records)} discovery records from {len(groups)} source groups; no model loaded.")
        return
    output = run_probes(config, args.experiment_name, args.results_root, granularity=args.granularity,
                        components=args.components, mlp_group_size=args.mlp_group_size,
                        max_source_groups=args.max_source_groups, target_labels=tuple(args.target_labels),
                        reference_labels=tuple(args.reference_labels), reference_aggregate=args.reference_aggregate,
                        top_k=args.top_k)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
