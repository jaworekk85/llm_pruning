"""Tokenizer-only audit of a composition dataset for one pinned model (no weights).

Measures every static and gold-staged prompt with the exact screen formatting,
checks context fit (prompt + max_new_tokens), answer-token boundaries and the
discovery tokens available to each calibration mode. Override --model-name and
--revision to audit another model with the same dataset/config.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from transformers import AutoConfig, AutoTokenizer

from experiments.icml2027.composition_config import CompositionConfig
from llm_pruning.linked_tasks import STATIC_VARIANTS, staged_record, validate_linked_records
from llm_pruning.prompt_records import load_prompt_records
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint
from llm_pruning.token_audit import audit_short_prompts, length_stats

GROUP_FIELDS = ("split", "variant", "template_id")
ARCHITECTURE_FIELDS = ("model_type", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                       "hidden_size", "intermediate_size", "max_position_embeddings", "use_sliding_window")


def audit_records(config):
    """All static variants plus staged prompts built from the gold intermediate."""
    episodes = validate_linked_records(load_prompt_records(config.dataset_path))
    records = []
    for _, episode in sorted(episodes.items()):
        records.extend(episode[v] for v in STATIC_VARIANTS)
        records.append(staged_record(episode, int(episode["a"].target)))
    return episodes, records


def calibration_pool_tokens(config, rows_by_id, episodes):
    """Discovery reference tokens per calibration mode, matching make_calibration's pool."""
    pools = {}
    for mode in config.calibration_modes:
        variants = ("composed",) if mode == "composed" else ("a", "b", "composed")
        ids = [e[v].id for e in episodes.values() if e["a"].split == "discovery"
               and e["a"].metadata["knowledge_scope"] == config.knowledge_scope
               and e["a"].metadata.get("case_role", "reference") == "reference" for v in variants]
        available = sum(rows_by_id[i]["prompt_tokens"] for i in ids)
        pools[mode] = {"records": len(ids), "tokens": available, "budget": config.calibration_token_budget,
                       "sufficient": available >= config.calibration_token_budget}
    return pools


def run_audit(config, experiment_name, results_root=REPO_ROOT / "results"):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", experiment_name or ""):
        raise ValueError("experiment_name must be a simple directory name")
    if not config.fixture_run and config.revision is None:
        raise ValueError("Pin an immutable model revision before auditing a pretrained tokenizer")
    output = results_root / experiment_name
    if output.exists():
        raise FileExistsError(f"Results already exist: {output}; use a new experiment_name")
    episodes, records = audit_records(config)
    settings = {**config.to_dict(), "audit_experiment_name": experiment_name}
    with RunArtifacts(output, REPO_ROOT, settings, run_kind="composition_token_audit",
                      dataset=file_fingerprint(config.dataset_path), fixture_run=config.fixture_run,
                      model={"identifier": config.model_name, "requested_revision": config.revision,
                             "weights_loaded": False}) as run:
        kwargs = {"revision": config.revision, "local_files_only": config.local_files_only}
        tokenizer = AutoTokenizer.from_pretrained(config.model_name, **kwargs)
        model_config = AutoConfig.from_pretrained(config.model_name, **kwargs)
        backend = getattr(tokenizer, "backend_tokenizer", None)
        run.manifest["model"].update(
            resolved_revision=getattr(model_config, "_commit_hash", None),
            architecture={key: getattr(model_config, key, None) for key in ARCHITECTURE_FIELDS},
            tokenizer_class=type(tokenizer).__name__,
            tokenizer_sha256=hashlib.sha256(backend.to_str().encode()).hexdigest() if backend else None)
        audit = audit_short_prompts(tokenizer, records, config.prompt_policy,
                                    context_limit=getattr(model_config, "max_position_embeddings", None),
                                    reserve_tokens=config.max_new_tokens, group_fields=GROUP_FIELDS)
        rows = audit.pop("rows")
        audit["calibration_pools"] = calibration_pool_tokens(config, {r["id"]: r for r in rows}, episodes)
        run.manifest["prompt_protocol"] = audit["protocol"]
        run.write_json("audit.json", audit)
        with (output / "token_lengths.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "group", "prompt_tokens", "answer_tokens"])
            writer.writeheader()
            writer.writerows(rows)
        total = audit["prompt_tokens"]
        answers = audit["answer_tokens"] or {}
        lines = ["# Composition token audit", "", "Status: complete. Tokenizer and config only; no weights loaded.",
                 f"Model: {config.model_name} @ {config.revision}; policy {config.prompt_policy}.",
                 f"Tokenizer sha256: {run.manifest['model']['tokenizer_sha256']}.",
                 f"Template sha256: {audit['protocol']['template_sha256']}.",
                 f"Records: {audit['record_count']} (static + gold-staged), all splits.",
                 f"Prompt tokens: min {total['min']}, median {total['median']}, p95 {total['p95']}, max {total['max']}.",
                 f"Context {audit['context_limit']} with {audit['reserve_tokens']} reserved: fits={audit['fits_context']}.",
                 f"Answers: {audit['answers_checked']} checked, {len(audit['boundary_failures'])} boundary failures, "
                 f"tokens {answers.get('min')}-{answers.get('max')}; multi-character answer tokens in "
                 f"{len(audit['answers_with_multi_character_tokens'])}/{audit['distinct_answers']} distinct answers.",
                 "Calibration pools (discovery reference): " + "; ".join(
                     f"{m}: {p['tokens']} tokens / budget {p['budget']}" for m, p in audit["calibration_pools"].items()),
                 "", "All splits pooled (per-split stats in audit.json):",
                 "| variant, layout | n | min | median | max |", "|---|---|---|---|---|"]
        pooled = {}
        for row in rows:
            pooled.setdefault(row["group"].split("|", 1)[1], []).append(row["prompt_tokens"])
        for name, values in sorted(pooled.items())[:40 - len(lines) - 1]:
            stats = length_stats(values)
            label = ", ".join(part.split("=", 1)[1] for part in name.split("|"))
            lines.append(f"| {label} | {stats['count']} | {stats['min']} | {stats['median']} | {stats['max']} |")
        lines.append("Full per-record lengths: token_lengths.csv.")
        run.complete(lines[:40], record_count=audit["record_count"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--model-name", help="Override the config model (same dataset/policy).")
    parser.add_argument("--revision", help="Pinned 40-hex revision for --model-name.")
    parser.add_argument("--dataset-path", type=Path, help="Override the config dataset (e.g. a local rebuild).")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()
    config = CompositionConfig.load(args.config)
    if args.model_name or args.revision:
        if not (args.model_name and args.revision):
            parser.error("--model-name and --revision must be given together")
        config = replace(config, model_name=args.model_name, revision=args.revision)
    if args.dataset_path:
        config = replace(config, dataset_path=args.dataset_path.resolve())
    output = run_audit(config, args.experiment_name, args.results_root)
    print((output / "summary.md").read_text(encoding="utf-8"), end="")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
