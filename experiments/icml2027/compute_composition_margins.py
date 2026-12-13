"""Dense teacher-forced answer margins for the screen's reference cohort.

Uses the same config, preflight and group cap as ``run_composition_screen.py``, so
margins align with that screen's reference episodes. Candidates are a closed set:
every number rendered in the shared context, plus count+addend sums for the
addition family; the gold answer is excluded. Dense model only; no selection.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

import torch

from experiments.icml2027.composition_config import CompositionConfig
from experiments.icml2027.probe_composition_components import answer_examples
from experiments.icml2027.run_composition_screen import preflight
from llm_pruning.alias_answers import alias_match
from llm_pruning.answer_margins import MARGIN_DEFINITION, alias_set_margin, answer_margins
from llm_pruning.linked_tasks import answer_type
from llm_pruning.prompt_records import load_prompt_records
from llm_pruning.models import load_model
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.short_answers import is_plain_policy, short_answer_protocol

VARIANTS = ("a", "b", "composed", "oracle")
CANDIDATE_RULE = ("All numbers rendered in the shared context (codes/units, values, filler); "
                  "for lookup_add also every count + addend; gold excluded.")
ALIAS_CANDIDATE_RULE = ("Alias-set answers: gold = every accepted alias (best one scored); alternatives = "
                        "every distinct primary answer of the same template and hop in the whole dataset "
                        "(first hop for A, final hop for B/composed/oracle), plus the intermediate entity "
                        "for composed/oracle; candidates the alias parser would accept as correct are excluded.")
FIELDS = ["record_id", "episode_id", "source_group_id", "variant", "template_id", "gold",
          "gold_logprob", "best_alternative", "best_alternative_logprob", "margin", "candidate_count"]


def candidate_numbers(record):
    case = record.metadata["symbolic_case"]
    family = record.metadata["task_family"]
    numbers = {n for _, n in case["entities"]} | {n for _, n in case.get("filler", [])}
    if family == "lookup_lookup":
        numbers |= {n for pair in case["values"] for n in pair}
    else:
        numbers |= {n + case["addend"] for _, n in case["entities"]}
    return sorted(numbers - {int(record.target)})


def alias_pools(dataset_path):
    """Distinct primary answers per (template, hop) over the whole dataset (all splits)."""
    pools = {}
    for record in load_prompt_records(dataset_path):
        variant = record.metadata.get("variant")
        if variant in VARIANTS and answer_type(record) == "alias_set":
            hop = "first" if variant == "a" else "final"
            pools.setdefault((record.metadata["template_id"], hop), set()).add(record.target.strip())
    return {key: sorted(values) for key, values in pools.items()}


def alias_candidates(record, pools):
    golds = list(record.metadata["gold_aliases"])
    hop = "first" if record.metadata["variant"] == "a" else "final"
    options = set(pools[(record.metadata["template_id"], hop)])
    if record.metadata["variant"] in ("composed", "oracle"):
        options.add(record.metadata["gold_intermediate"].strip())
    alternatives = sorted(o for o in options if not alias_match(o, golds))
    if not alternatives:
        raise ValueError(f"{record.id}: no alternatives left after excluding accepted answers")
    return golds, alternatives


def alias_margins(loaded, records, config, protocol):
    pools = alias_pools(config.dataset_path)
    prefix = " " if is_plain_policy(config.prompt_policy) else ""
    examples = answer_examples(records, loaded.tokenizer, config.prompt_policy)
    margins = []
    for index, (record, example) in enumerate(zip(records, examples, strict=True)):
        golds, alternatives = alias_candidates(record, pools)
        m = alias_set_margin(loaded, example.prompt, [prefix + g for g in golds], [prefix + a for a in alternatives],
                             add_special_tokens=protocol["add_special_tokens"], batch_size=max(config.batch_size, 32))
        margins.append(m)
        if (index + 1) % 500 == 0:
            print(f"margins {index + 1}/{len(records)}", flush=True)
    return margins


def reference_records(config):
    episodes, _ = preflight(config)
    reference = {k: e for k, e in episodes.items() if e["a"].metadata.get("case_role", "reference") == "reference"}
    if not reference:
        raise ValueError("No reference episodes in the configured cohort")
    return [e[v] for _, e in sorted(reference.items()) for v in VARIANTS]


def chain_overlap(rows):
    """Share of composed margins inside the range of weaker-link (min A,B) margins."""
    by_episode = {}
    for row in rows:
        by_episode.setdefault(row["episode_id"], {})[row["variant"]] = row["margin"]
    composed = [v["composed"] for v in by_episode.values()]
    chain = [min(v["a"], v["b"]) for v in by_episode.values()]
    low, high = min(chain), max(chain)
    return composed, chain, sum(low <= m <= high for m in composed) / len(composed)


def run_margins(config, experiment_name, results_root=REPO_ROOT / "results"):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", experiment_name or ""):
        raise ValueError("experiment_name must be a simple directory name")
    output = results_root / experiment_name
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    records = reference_records(config)
    kinds = {answer_type(r) for r in records}
    if len(kinds) != 1:
        raise ValueError(f"Mixed answer types in the cohort: {sorted(kinds)}")
    alias = kinds == {"alias_set"}
    candidate_rule = ALIAS_CANDIDATE_RULE if alias else CANDIDATE_RULE
    if not config.fixture_run and config.revision is None:
        raise ValueError("Pin an immutable model revision before a pretrained research run")
    settings = {**config.to_dict(), "margin_experiment_name": experiment_name, "variants": list(VARIANTS)}
    with RunArtifacts(output, REPO_ROOT, settings, run_kind="composition_answer_margins",
                      dataset=file_fingerprint(config.dataset_path),
                      model={"identifier": config.model_name, "requested_revision": config.revision},
                      measurement_definitions={"margin": MARGIN_DEFINITION, "candidates": candidate_rule},
                      fixture_run=config.fixture_run) as run:
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        loaded = load_model(config.model_name, device=config.device, dtype=config.dtype,
                            revision=config.revision, local_files_only=config.local_files_only)
        protocol = short_answer_protocol(loaded.tokenizer, config.prompt_policy)
        run.manifest["model"].update(resolved_revision=getattr(loaded.model.config, "_commit_hash", None),
                                     device=str(loaded.device), dtype=str(loaded.model.dtype))
        run.manifest["prompt_protocol"] = protocol
        run.write_json("manifest.json", run.manifest)
        if alias:
            margins = alias_margins(loaded, records, config, protocol)
        else:
            examples = answer_examples(records, loaded.tokenizer, config.prompt_policy)
            prefix = " " if is_plain_policy(config.prompt_policy) else ""
            alternatives = {r.id: [prefix + str(n) for n in candidate_numbers(r)] for r in records}
            margins = answer_margins(loaded, examples, alternatives, add_special_tokens=protocol["add_special_tokens"],
                                     batch_size=config.batch_size)
        rows = [{"record_id": r.id, "episode_id": r.metadata["episode_id"],
                 "source_group_id": r.metadata["source_group_id"], "variant": r.metadata["variant"],
                 "template_id": r.metadata["template_id"], "gold": r.target, "gold_logprob": m.gold_logprob,
                 "best_alternative": m.best_alternative.strip(), "best_alternative_logprob": m.best_alternative_logprob,
                 "margin": m.margin, "candidate_count": m.candidate_count} for r, m in zip(records, margins, strict=True)]
        with (output / "margins.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        per_variant = {v: [row["margin"] for row in rows if row["variant"] == v] for v in VARIANTS}
        stats = {v: {"median": statistics.median(x), "gold_wins_rate": sum(m > 0 for m in x) / len(x)}
                 for v, x in per_variant.items()}
        composed, chain, overlap = chain_overlap(rows)
        stats["weaker_link_min_a_b"] = {"median": statistics.median(chain),
                                        "gold_wins_rate": sum(m > 0 for m in chain) / len(chain)}
        lines = ["# Composition answer margins (dense)", "", "Status: complete.",
                 f"Split: {config.split}; reference episodes: {len(composed)}; records: {len(rows)}.",
                 f"Margin: {MARGIN_DEFINITION}", f"Candidates: {candidate_rule}", "",
                 "| Variant | Median margin | Gold wins closed set |", "|---|---|---|"]
        lines += [f"| {k} | {s['median']:.2f} | {s['gold_wins_rate']:.3f} |" for k, s in stats.items()]
        lines += ["", f"Composed margins inside weaker-link range: {overlap:.3f}.",
                  "Teacher-forced covariate, not generation accuracy. Analyse with analyze_composition_margins.py."]
        run.complete(lines, record_count=len(rows), margin_summary=stats, composed_inside_chain_range=overlap)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--validate-only", action="store_true", help="Check cohort and candidates; no model.")
    args = parser.parse_args()
    config = CompositionConfig.load(args.config)
    if args.validate_only:
        records = reference_records(config)
        if all(answer_type(r) == "alias_set" for r in records):
            pools = alias_pools(config.dataset_path)
            counts = [len(alias_candidates(r, pools)[1]) for r in records]
            sizes = [min(counts), statistics.median(counts), max(counts)]
        else:
            sizes = sorted({len(candidate_numbers(r)) for r in records})
        print(f"Valid: {len(records)} reference records ({config.split}); candidates per record: {sizes}; no model loaded.")
        return
    output = run_margins(config, args.experiment_name, args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
