"""Import MuSiQue-Answerable 2-hop questions as linked, context-supplied alias-set episodes.

Source: ``musique_ans_v1.0_dev.jsonl`` of MuSiQue (Trivedi et al., TACL 2022; CC BY 4.0), the official
release file, here from the Hugging Face mirror ``dgslibisey/MuSiQue`` (pinned revision; sha256 checked,
identical in a second mirror).

Per 2-hop question (episode), every variant sees the SAME context: the two supporting paragraphs plus
``distractors`` non-supporting paragraphs of the same item, in a seeded order. Then:
- A = the first decomposition step (gold: its answer);
- B = the second step with ``#1`` replaced by the first answer (gold: final answer + aliases); with
  ``{intermediate}`` in place of the answer it is the staged template;
- composed = the original MuSiQue question;
- oracle = a stated bridge (our construction) followed by the composed question.
Decomposition steps written as ``subject >> relation`` (Wikidata-style) become "What is the {relation} of
{subject}?" (our template; ``hop_form`` records it). Splits: connected components of shared decomposition
steps and identical prompts, stratified by hop form. Exclusions are counted in audit.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from llm_pruning.alias_answers import alias_match, normalize_answer
from llm_pruning.fact_splits import check_fractions, connected_components, stratified_component_splits
from llm_pruning.linked_tasks import validate_linked_records
from llm_pruning.prompt_records import PromptRecord
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint

BENCHMARK_ID = "musique_2hop_context_v1"
SOURCE = "MuSiQue-Answerable v1.0 dev (Trivedi et al. 2022; HF mirror dgslibisey/MuSiQue@c8f4f8c9)"
PINNED_SHA256 = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
INSTRUCTION = "Answer the question using the passages."


def _norm(text):
    return " ".join(text.lower().split())


def step_question(text):
    """Natural-language step, or our template for 'subject >> relation' steps."""
    if " >> " in text:
        subject, relation = (part.strip() for part in text.split(" >> ", 1))
        return f"What is the {relation} of {subject}?", "relation_template"
    return text.strip(), "natural"


def scorable(values):
    out = [str(v).strip() for v in values]
    return list(dict.fromkeys(v for v in out if v and normalize_answer(v)))


def context_block(item, distractors, rng):
    support = [p for p in item["paragraphs"] if p["is_supporting"]]
    others = [p for p in item["paragraphs"] if not p["is_supporting"]]
    chosen = support + rng.sample(others, min(distractors, len(others)))
    rng.shuffle(chosen)
    return "\n\n".join(f"{p['title']}: {' '.join(p['paragraph_text'].split())}" for p in chosen)


def build_records(items, *, seed=2027, distractors=2, fractions=None):
    fractions = check_fractions(fractions or {"discovery": .4, "validation": .3, "test": .3})
    excluded = Counter()
    kept = []
    for item in items:
        if not item["id"].startswith("2hop") or not item.get("answerable", True):
            excluded["not_answerable_2hop"] += 1
            continue
        first_step, second_step = item["question_decomposition"]
        q1, form1 = step_question(first_step["question"])
        raw2, form2 = step_question(second_step["question"])
        if raw2.count("#1") != 1 or "{" in raw2 or "}" in raw2 or "#1" in q1:
            excluded["second_step_without_single_bridge"] += 1
            continue
        first = scorable([first_step["answer"]])
        final = scorable([item["answer"], *item.get("answer_aliases", [])])
        if not first or not final:
            excluded["unscorable_answer"] += 1
            continue
        if alias_match(first[0], final):  # echoing the intermediate would score as correct
            excluded["intermediate_equals_final"] += 1
            continue
        if first[0].lower() in item["question"].lower():
            excluded["intermediate_in_composed_question"] += 1
            continue
        kept.append((item, q1, raw2, first, final, "natural" if form1 == form2 == "natural" else "templated"))
    groups = connected_components([
        [*(("step", str(s["id"])) for s in item["question_decomposition"]),
         *(("prompt", _norm(text)) for text in (q1, item["question"]))]
        for item, q1, *_ in kept], prefix="musique_cc")
    split_of = stratified_component_splits(groups, [k[5] for k in kept], seed, fractions)
    records = []
    for group, (item, q1, raw2, first, final, form) in zip(groups, kept, strict=True):
        rng = random.Random(f"{seed}:{item['id']}")
        context = context_block(item, distractors, rng)
        bridge = first[0]
        staged = raw2.replace("#1", "{intermediate}")
        episode = f"musique.{item['id']}"
        shared = {"episode_id": episode, "source_group_id": group, "fact_group_id": group,
                  "knowledge_scope": "context_supplied", "dataset_role": "imported_benchmark",
                  "staged_b_template": f"{INSTRUCTION}\n\n{context}\n\nQuestion: {staged}",
                  "gold_intermediate": bridge, "answer_type": "alias_set", "intermediate_aliases": first,
                  "benchmark_id": BENCHMARK_ID, "case_role": "reference", "task_family": "musique_2hop",
                  "template_id": f"musique_{form}", "bridge_type": form, "musique_id": item["id"],
                  "distractors": distractors}
        questions = {"a": (q1, bridge, first), "b": (staged.replace("{intermediate}", bridge), final[0], final),
                     "composed": (item["question"], final[0], final),
                     "oracle": (f"{q1} {bridge}. {item['question']}", final[0], final)}
        for variant, (question, target, gold) in questions.items():
            records.append(PromptRecord(
                id=f"{episode}.{variant}", domain="factual_composition",
                prompt=f"{INSTRUCTION}\n\n{context}\n\nQuestion: {question}",
                split=split_of[group], source_type="imported_benchmark", source_name=SOURCE,
                prompt_type="question", difficulty=form, language="en", target=target, license="CC BY 4.0",
                capability="context_two_hop_composition", task=variant,
                metadata={**shared, "variant": variant, "gold_aliases": gold}))
    validate_linked_records(records)
    reference = [r for r in records if r.task == "a"]
    sizes = Counter(groups)
    audit = {"benchmark_id": BENCHMARK_ID, "input_items": len(items), "episodes": len(kept),
             "excluded": dict(excluded), "seed": seed, "distractors": distractors, "fractions": fractions,
             "components": len(sizes), "largest_components": sorted(sizes.values(), reverse=True)[:5],
             "episodes_per_split": dict(Counter(r.split for r in reference)),
             "episodes_per_split_and_form": {f"{s}/{g}": n for (s, g), n in sorted(
                 Counter((r.split, r.metadata["bridge_type"]) for r in reference).items())},
             "split_unit": "connected component of shared decomposition steps and prompt text"}
    return records, audit


def import_dataset(jsonl_path, output_dir, *, seed=2027, distractors=2, expected_sha256=PINNED_SHA256):
    if output_dir.exists():
        raise FileExistsError(f"Dataset directory already exists: {output_dir}")
    source = file_fingerprint(jsonl_path)
    if expected_sha256 is not None and source["sha256"] != expected_sha256:
        raise ValueError("MuSiQue file does not match the pinned sha256")
    items = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records, audit = build_records(items, seed=seed, distractors=distractors)
    config = {"importer": BENCHMARK_ID, "seed": seed, "distractors": distractors, "source": SOURCE,
              "expected_sha256": expected_sha256}
    with RunArtifacts(output_dir, REPO_ROOT, config, run_kind="musique_import", source=source) as run:
        with (output_dir / "records.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(asdict(record), ensure_ascii=False, allow_nan=False) + "\n")
        run.write_json("audit.json", audit)
        run.complete(["# MuSiQue 2-hop import (context-supplied)", "",
            "Status: complete; no model inference.",
            f"Items {audit['input_items']} -> episodes {audit['episodes']}; excluded {audit['excluded']}.",
            f"Episodes per split: {audit['episodes_per_split']}; by form {audit['episodes_per_split_and_form']}.",
            f"Components: {audit['components']} (largest {audit['largest_components']}); split by component.",
            f"Context per episode (all variants): 2 supporting + {distractors} distractor paragraphs, seeded order.",
            "Variants a/b/composed/oracle; alias-set answers (alias_match_v1). Oracle and relation templates are ours.",
            "Gold lists are the source's; other valid surface forms score as wrong (accuracy is a lower bound)."],
            dataset=file_fingerprint(output_dir / "records.jsonl"), **audit)
    return output_dir / "records.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--distractors", type=int, default=2)
    args = parser.parse_args()
    path = import_dataset(args.jsonl, args.output_dir, seed=args.seed, distractors=args.distractors)
    print((path.parent / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
