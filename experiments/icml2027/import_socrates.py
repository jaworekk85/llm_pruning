"""Import SOCRATES (closed-book two-hop facts) as linked alias-set episodes; no model.

Source: HF ``soheeyang/SOCRATES`` ``SOCRATES_v1.csv`` (CC BY 4.0; Yang et al., Findings
ACL 2025), pinned revision 7c2cf59. Design: ``docs/factual_composition_design.md``.

Per row (episode): A = ``r1(e1).blank`` (gold bridge e2), B = ``r2.template`` filled with
the bridge plus `` ___`` (gold e3), composed = ``r2(r1(e1)).blank``, oracle = composed
with the bridge stated after the bridge description (``... in Turin (2022), ...``).
Null-entity prompts are stored on the composed record as guess controls.

Splits are seeded and stratified by bridge type over connected components of shared
facts: first hop (r1, e1) and second hop (r2, e2), with entity keys = Wikidata QID or,
when the QID is empty (most years), the value. No fact is shared across splits.
Identical prompt texts are also joined, so no input crosses splits. Exclusions
(counted in audit.json): question texts whose gold differs across rows beyond aliases
(e.g. multi-laureate years), templates without exactly one ``{}``, and rows whose
composed prompt does not contain the bridge description exactly once (no oracle).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from llm_pruning.alias_answers import normalize_answer
from llm_pruning.linked_tasks import validate_linked_records
from llm_pruning.prompt_records import PromptRecord
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint

BENCHMARK_ID = "socrates_v1"
SOURCE = "SOCRATES_v1 (soheeyang/SOCRATES@7c2cf59689afde52b16ce41222b43563ba3b49f3)"
PINNED_SHA256 = "7c24c81bd09e6362e9312dad768c6d54984c37c7c87812b8c1d3d2c65cab19c0"
SPLITS = ("discovery", "validation", "test")
CO_OCCURRENCE = ("wimbd.dolma(e1,e2)", "wimbd.dolma(e2,e3)", "wimbd.dolma(e1,e3)", "wimbd.dolma(e1,e2,e3)",
                 "searchcount(e1,e3)")


def read_rows(path):
    csv.field_size_limit(1 << 30)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def entity_key(row, entity):
    return row[f"{entity}.wikidata_qid"] or "value:" + row[f"{entity}.value"]


def aliases(row, entity):
    """Flattened alias groups, gold value first, duplicates removed in order."""
    groups = ast.literal_eval(row[f"{entity}.aliases"]) if row[f"{entity}.aliases"].strip() else ()
    flat = [row[f"{entity}.value"], *(alias for group in groups for alias in (group if isinstance(group, tuple) else (group,)))]
    return list(dict.fromkeys(str(alias) for alias in flat if str(alias).strip()))


def _find_once(text, needle):
    lowered, target = text.lower(), needle.lower()
    first = lowered.find(target)
    if first < 0 or lowered.find(target, first + 1) >= 0:
        return None
    return first


def episode_prompts(row):
    """(a, b, composed, oracle, staged_b_template) or an exclusion reason."""
    for key in ("r1.template", "r2.template"):
        if row[key].count("{}") != 1 or row[key].replace("{}", "").count("{") or row[key].replace("{}", "").count("}"):
            return "template_placeholder"
    staged = row["r2.template"].replace("{}", "{intermediate}") + " ___"
    composed = row["r2(r1(e1)).blank.prompt"]
    description = row["mu.value"]
    start = _find_once(composed, description)
    if start is None or not description.strip():
        return "oracle_unbuildable"
    end = start + len(description)
    oracle = f"{composed[:end]} ({row['e2.value']}){composed[end:]}"
    return row["r1(e1).blank.prompt"], staged.format(intermediate=row["e2.value"]), composed, oracle, staged


def components(rows, prompts):
    """Union of facts (by QID and by value) and of identical prompt texts."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for row, built in zip(rows, prompts, strict=True):
        nodes = [("r1", row["r1.category"], entity_key(row, "e1")), ("r1", row["r1.category"], row["e1.value"]),
                 ("r2", row["r2.category"], entity_key(row, "e2")), ("r2", row["r2.category"], row["e2.value"]),
                 *(("prompt", " ".join(text.lower().split())) for text in built[:4])]
        for node in nodes[1:]:
            parent[find(node)] = find(nodes[0])
    roots = [find(("r1", row["r1.category"], entity_key(row, "e1"))) for row in rows]
    order = {root: index for index, root in enumerate(dict.fromkeys(roots))}
    return [f"socrates_cc{order[root]:04d}" for root in roots]


def assign_splits(rows, groups, seed, fractions):
    """Seeded greedy assignment of whole components, stratified by bridge type (rows)."""
    by_type = defaultdict(Counter)
    for row, group in zip(rows, groups):
        by_type[row["e2.rough_category"]][group] += 1
    split_of = {}
    rng = random.Random(seed)
    for bridge_type in sorted(by_type):
        sizes = by_type[bridge_type]
        names = sorted(sizes)
        rng.shuffle(names)
        names.sort(key=lambda name: -sizes[name])  # stable: shuffled order breaks size ties
        filled = Counter()
        total = sum(sizes.values())
        for name in names:
            deficit = {split: fractions[split] * total - filled[split] for split in SPLITS}
            choice = max(SPLITS, key=lambda split: (deficit[split], -SPLITS.index(split)))
            split_of[name] = choice
            filled[choice] += sizes[name]
    return split_of


def build_records(rows, *, seed=2027, fractions=None):
    fractions = fractions or {"discovery": .4, "validation": .3, "test": .3}
    if set(fractions) != set(SPLITS) or abs(sum(fractions.values()) - 1) > 1e-9 or min(fractions.values()) <= 0:
        raise ValueError("fractions must give positive discovery/validation/test shares summing to 1")
    excluded = Counter()
    candidates = []
    for row in rows:
        built = episode_prompts(row)
        if isinstance(built, str):
            excluded[built] += 1
        else:
            candidates.append((row, built))
    # One question text must have one answer: a hop whose gold differs (not an alias of
    # each other) across rows is ambiguous, e.g. several laureates in one year.
    ambiguous = set()
    for hop, index, entity in (("first", 0, "e2"), ("second", 1, "e3")):
        by_prompt = defaultdict(list)
        for row, built in candidates:
            by_prompt[" ".join(built[index].lower().split())].append(row)
        for text, group in by_prompt.items():
            names = [{normalize_answer(alias) for alias in aliases(row, entity)} for row in group]
            values = [normalize_answer(row[f"{entity}.value"]) for row in group]
            if any(value not in other for value in values for other in names):
                ambiguous.update((hop, row["uid"]) for row in group)
    kept, prompts = [], []
    for row, built in candidates:
        reasons = sorted(hop for hop in ("first", "second") if (hop, row["uid"]) in ambiguous)
        if reasons:
            excluded[f"multi_answer_{reasons[0]}_hop"] += 1
            continue
        kept.append(row)
        prompts.append(built)
    groups = components(kept, prompts)
    split_of = assign_splits(kept, groups, seed, fractions)
    records = []
    b_matches = 0
    for row, group, (a, b, composed, oracle, staged) in zip(kept, groups, prompts, strict=True):
        b_matches += b == row["r2(e2).blank.prompt"]
        bridge, final = aliases(row, "e2"), aliases(row, "e3")
        shared = {"episode_id": f"socrates_v1.{row['uid']}", "source_group_id": group, "fact_group_id": group,
                  "knowledge_scope": "parametric_recall", "dataset_role": "imported_benchmark",
                  "staged_b_template": staged, "gold_intermediate": row["e2.value"], "answer_type": "alias_set",
                  "intermediate_aliases": bridge, "benchmark_id": BENCHMARK_ID, "case_role": "reference",
                  "task_family": "socrates_two_hop", "template_id": row["category"],
                  "bridge_type": row["e2.rough_category"], "rough_category": row["rough_category"],
                  "socrates_uid": row["uid"], "socrates_tid": row["tid"],
                  "co_occurrence": {key: row.get(key, "") for key in CO_OCCURRENCE}}
        variants = {"a": (a, row["e2.value"], bridge), "b": (b, row["e3.value"], final),
                    "composed": (composed, row["e3.value"], final), "oracle": (oracle, row["e3.value"], final)}
        for variant, (prompt, target, gold) in variants.items():
            metadata = {**shared, "variant": variant, "gold_aliases": gold}
            if variant == "composed":
                metadata["guess_controls"] = {"null_bridge_prompt": row["r2(e2.null).blank.prompt"],
                                              "null_head_prompt": row["r2(r1(e1.null)).blank.prompt"]}
            records.append(PromptRecord(
                id=f"socrates_v1.{row['uid']}.{variant}", domain="factual_composition", prompt=prompt,
                split=split_of[group], source_type="imported_benchmark", source_name=SOURCE,
                prompt_type="fill_blank", difficulty=row["e2.rough_category"], language="en", target=target,
                license="CC-BY-4.0", capability="parametric_two_hop_composition", task=variant, metadata=metadata))
    validate_linked_records(records)
    reference = [r for r in records if r.task == "a"]
    sizes = Counter(groups)
    audit = {"benchmark_id": BENCHMARK_ID, "input_rows": len(rows), "episodes": len(kept),
             "excluded": dict(excluded), "seed": seed, "fractions": fractions,
             "components": len(sizes), "largest_components": sorted(sizes.values(), reverse=True)[:5],
             "episodes_per_split": dict(Counter(r.split for r in reference)),
             "components_per_split": dict(Counter(split_of[g] for g in sizes)),
             "episodes_per_split_and_bridge_type": {f"{s}/{t}": n for (s, t), n in sorted(
                 Counter((r.split, r.metadata["bridge_type"]) for r in reference).items())},
             "b_prompt_equals_source_blank_prompt": b_matches,
             "split_unit": "connected component of shared first-hop (r1,e1) and second-hop (r2,e2) facts"}
    return records, audit


def import_dataset(csv_path, output_dir, *, seed=2027, expected_sha256=PINNED_SHA256):
    if output_dir.exists():
        raise FileExistsError(f"Dataset directory already exists: {output_dir}")
    source = file_fingerprint(csv_path)
    if expected_sha256 is not None and source["sha256"] != expected_sha256:
        raise ValueError("SOCRATES CSV does not match the pinned sha256")
    records, audit = build_records(read_rows(csv_path), seed=seed)
    config = {"importer": BENCHMARK_ID, "seed": seed, "source": SOURCE, "expected_sha256": expected_sha256}
    with RunArtifacts(output_dir, REPO_ROOT, config, run_kind="socrates_import", source=source) as run:
        with (output_dir / "records.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(asdict(record), ensure_ascii=False, allow_nan=False) + "\n")
        run.write_json("audit.json", audit)
        run.complete(["# SOCRATES import (closed-book two-hop)", "", "Status: complete; no model inference.",
            f"Rows {audit['input_rows']} -> episodes {audit['episodes']}; excluded {audit['excluded']}.",
            f"Episodes per split: {audit['episodes_per_split']}.",
            f"Components: {audit['components']} (largest {audit['largest_components']}); split by component, "
            "stratified by bridge type; no fact crosses splits.",
            f"B prompt equals source blank prompt in {audit['b_prompt_equals_source_blank_prompt']} episodes.",
            "Variants a/b/composed/oracle; alias-set answers (alias_match_v1); null-entity guess controls on composed.",
            "Oracle (bridge stated in parentheses) is our construction, not part of SOCRATES.",
            "Model competence, guessability and contamination are not evaluated here."],
            dataset=file_fingerprint(output_dir / "records.jsonl"), **audit)
    return output_dir / "records.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    path = import_dataset(args.csv, args.output_dir, seed=args.seed)
    print((path.parent / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
