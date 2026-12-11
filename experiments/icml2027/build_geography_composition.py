"""Build a closed-book two-hop geography benchmark from a Wikidata snapshot; no model.

Input: a ``fetch_geography_facts.py`` directory (raw SPARQL JSON, CC0). Relations
(head -> values): country capital / continent / currency / official language / highest
point / largest city (most populous city in the snapshot, kept only when it exceeds the
runner-up by ``LARGEST_MARGIN``), city / lake / mountain -> country, river -> mouth,
city -> river or body of water (P206), mountain -> range, sea or ocean -> coastal
countries, continent -> most populous country (same margin rule).

Episodes compose a single-valued first hop (head -> bridge) with a second hop on the
bridge, e.g. "What is the capital of the country where Lake Balaton is located?".
Final hops may have several answers (official languages, coastal countries, rivers):
any listed answer counts (alias-set union). A = first-hop question, B = second-hop
question on the gold bridge (also the staged template), composed = second hop on the
bridge description, oracle = a bridge statement followed by the composed question.
Splits: connected components of shared facts and prompts, stratified by composition.
Exclusions (audit.json): multi-valued first hops, unlabelled or unscorable answers,
bridges named inside the head (e.g. Luxembourg City), and a city that is the bridge's
capital or largest city when the second hop asks for it.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from llm_pruning.alias_answers import normalize_answer
from llm_pruning.fact_splits import check_fractions, connected_components, stratified_component_splits
from llm_pruning.linked_tasks import validate_linked_records
from llm_pruning.prompt_records import PromptRecord
from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint

BENCHMARK_ID = "geography_two_hop_v1"
LARGEST_MARGIN = 1.3
MIN_ALIAS_CHARS = 2

# relation -> (question on {x}, bridge description of {x}, statement "{x} ... {y}.")
RELATIONS = {
    "capital": ("What is the capital of {x}?", "the capital of {x}", "The capital of {x} is {y}."),
    "continent": ("On which continent is {x}?", None, None),
    "currency": ("What is the currency of {x}?", None, None),
    "language": ("What is an official language of {x}?", None, None),
    "highest_point": ("What is the highest mountain in {x}?", "the highest mountain in {x}",
                      "The highest mountain in {x} is {y}."),
    "largest_city": ("What is the largest city in {x}?", "the largest city in {x}", "The largest city in {x} is {y}."),
    "country_of": ("In which country is {x} located?", "the country where {x} is located", "{x} is located in {y}."),
    "mouth": ("Into which body of water does the {x} flow?", "the body of water into which the {x} flows",
              "The {x} flows into {y}."),
    "water": ("On which river or body of water does {x} lie?", None, None),
    "range": ("In which mountain range is {x}?", None, None),
    "coast": ("Name a country with a coastline on {x}.", None, None),
    "most_populous": ("What is the most populous country in {x}?", "the most populous country in {x}",
                      "The most populous country in {x} is {y}."),
}

# Article placed before a *named* bridge in second-hop questions (descriptions carry their own).
NAMED_PREFIX = {"coast": "the "}

# composition -> (first relation, head kind, second relation)
COMPOSITIONS = {
    **{f"city_country_{r}": ("country_of", "city", r) for r in ("capital", "currency", "continent", "language")},
    **{f"lake_country_{r}": ("country_of", "lake", r) for r in ("capital", "currency", "continent", "language")},
    **{f"mountain_country_{r}": ("country_of", "mountain", r) for r in ("capital", "currency", "continent", "language")},
    **{f"populous_country_{r}": ("most_populous", "continent", r) for r in ("capital", "currency", "language")},
    "capital_water": ("capital", "country", "water"),
    "largest_city_water": ("largest_city", "country", "water"),
    "highest_point_range": ("highest_point", "country", "range"),
    "river_mouth_coast": ("mouth", "river", "coast"),
}


def _qid(cell):
    return cell["value"].rsplit("/", 1)[-1]


def load_snapshot(directory):
    def rows(name):
        return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))["results"]["bindings"]

    def pairs(name):
        out = defaultdict(list)
        for row in rows(name):
            if row["value"]["type"] == "uri" and "/entity/Q" in row["value"]["value"]:
                value = _qid(row["value"])
                if value not in out[_qid(row["item"])]:
                    out[_qid(row["item"])].append(value)
        return out

    labels, aliases, links = {}, defaultdict(list), {}
    for row in rows("labels"):
        item = _qid(row["item"])
        if "label" in row:
            labels[item] = row["label"]["value"]
        if "alias" in row and row["alias"]["value"] not in aliases[item]:
            aliases[item].append(row["alias"]["value"])
        if "links" in row:
            links[item] = int(row["links"]["value"])
    population = {}
    for name in ("country_population", "city_country"):
        for row in rows(name):
            if "number" in row:
                item = _qid(row["item"])
                population[item] = max(population.get(item, 0), float(row["number"]["value"]))
    return {"pairs": {name: pairs(name) for name in (
                "country_capital", "country_continent", "country_currency", "country_language",
                "country_highest_point", "country_water", "city_country", "city_water", "capital_water",
                "lake_country", "river_mouth", "mountain_range", "mountain_country")},
            "labels": labels, "aliases": aliases, "links": links, "population": population}


def _unique_max(candidates, population):
    ranked = sorted(candidates, key=lambda q: -population.get(q, 0))
    if not ranked or population.get(ranked[0], 0) <= 0:
        return None
    if len(ranked) > 1 and population[ranked[0]] < LARGEST_MARGIN * population.get(ranked[1], 0):
        return None
    return ranked[0]


def relations(snapshot):
    """relation -> head kind -> {head: [values]}."""
    p, population = snapshot["pairs"], snapshot["population"]
    countries = set(p["country_capital"]) | set(p["country_continent"]) | set(p["country_currency"])
    # Fetched P17 values may be historical or non-sovereign entities: keep sovereign states only.
    for name in ("city_country", "lake_country", "mountain_country"):
        p[name] = {head: [v for v in values if v in countries] for head, values in p[name].items()}
        p[name] = {head: values for head, values in p[name].items() if values}
    cities_by_country = defaultdict(list)
    for city, values in p["city_country"].items():
        if len(values) == 1:
            cities_by_country[values[0]].append(city)
    by_continent = defaultdict(list)
    for country, continents in p["country_continent"].items():
        for continent in continents:
            by_continent[continent].append(country)
    coast = defaultdict(list)
    for country, waters in p["country_water"].items():
        for water in waters:
            coast[water].append(country)
    water = defaultdict(list)
    for name in ("city_water", "capital_water"):
        for city, values in p[name].items():
            water[city].extend(v for v in values if v not in water[city])
    largest = {c: [q] for c in countries if (q := _unique_max(cities_by_country.get(c, []), population))}
    populous = {k: [q] for k, v in by_continent.items() if (q := _unique_max(v, population))}
    return {
        "capital": {"country": p["country_capital"]}, "continent": {"country": p["country_continent"]},
        "currency": {"country": p["country_currency"]}, "language": {"country": p["country_language"]},
        "highest_point": {"country": p["country_highest_point"]}, "largest_city": {"country": largest},
        "country_of": {"city": p["city_country"], "lake": p["lake_country"], "mountain": p["mountain_country"]},
        "mouth": {"river": p["river_mouth"]}, "water": {"city": dict(water)}, "range": {"mountain": p["mountain_range"]},
        "coast": {"water": dict(coast)}, "most_populous": {"continent": populous},
    }


def names(snapshot, item):
    """Label first, then aliases with a scorable normalized form of >= MIN_ALIAS_CHARS."""
    label = snapshot["labels"].get(item)
    if not label or len(normalize_answer(label)) < MIN_ALIAS_CHARS:
        return []
    out = [label, *snapshot["aliases"].get(item, [])]
    return list(dict.fromkeys(a for a in out if len(normalize_answer(a)) >= MIN_ALIAS_CHARS))


def _within(short, long):
    return f" {normalize_answer(short)} " in f" {normalize_answer(long)} "


def candidates(snapshot):
    rel = relations(snapshot)
    excluded = Counter()
    out = []
    for composition, (first, kind, second) in COMPOSITIONS.items():
        second_maps = rel[second]
        second_kind = next(iter(second_maps))
        for head, bridges in sorted(rel[first][kind].items()):
            if len(bridges) != 1:
                excluded["multi_valued_first_hop"] += 1
                continue
            bridge = bridges[0]
            finals = second_maps[second_kind].get(bridge, [])
            head_names, bridge_names = names(snapshot, head), names(snapshot, bridge)
            final_names = list(dict.fromkeys(n for f in finals for n in names(snapshot, f)))
            if not finals:
                excluded["no_second_hop_fact"] += 1
                continue
            if not head_names or not bridge_names or not final_names:
                excluded["unlabelled_or_unscorable"] += 1
                continue
            if _within(bridge_names[0], head_names[0]) or any(_within(f, head_names[0]) for f in final_names[:1]):
                excluded["answer_named_in_head"] += 1
                continue
            if kind == "city" and second in ("capital", "largest_city") and head in (
                    rel[second]["country"].get(bridge, [])):
                excluded["head_is_requested_city"] += 1
                continue
            out.append({"composition": composition, "first": first, "second": second, "head": head,
                        "bridge": bridge, "finals": finals, "head_name": head_names[0],
                        "bridge_names": bridge_names, "final_names": final_names})
    return out, excluded


def build_records(snapshot, *, seed=2027, fractions=None):
    fractions = check_fractions(fractions or {"discovery": .4, "validation": .3, "test": .3})
    items, excluded = candidates(snapshot)
    prompts = []
    for item in items:
        question1, description, statement = RELATIONS[item["first"]]
        question2 = RELATIONS[item["second"]][0]
        bridge = item["bridge_names"][0]
        composed = question2.format(x=description.format(x=item["head_name"]))
        prefix = NAMED_PREFIX.get(item["second"], "")
        prompts.append({"a": question1.format(x=item["head_name"]), "b": question2.format(x=prefix + bridge),
                        "composed": composed,
                        "oracle": f"{statement.format(x=item['head_name'], y=bridge)} {composed}",
                        "staged": question2.replace("{x}", prefix + "{intermediate}")})
    groups = connected_components([
        [("fact", item["first"], item["head"]), ("fact", item["second"], item["bridge"]),
         *(("prompt", " ".join(p[v].lower().split())) for v in ("a", "b", "composed"))]
        for item, p in zip(items, prompts, strict=True)], prefix="geo_cc")
    split_of = stratified_component_splits(groups, [item["composition"] for item in items], seed, fractions)
    records = []
    for index, (item, group, p) in enumerate(zip(items, groups, prompts, strict=True)):
        episode = f"geo.{item['composition']}.{item['head']}"
        shared = {"episode_id": episode, "source_group_id": group, "fact_group_id": group,
                  "knowledge_scope": "parametric_recall", "dataset_role": "imported_benchmark",
                  "staged_b_template": p["staged"], "gold_intermediate": item["bridge_names"][0],
                  "answer_type": "alias_set", "intermediate_aliases": item["bridge_names"],
                  "benchmark_id": BENCHMARK_ID, "case_role": "reference", "task_family": "geography_two_hop",
                  "template_id": item["composition"], "bridge_type": item["composition"],
                  "wikidata": {"head": item["head"], "bridge": item["bridge"], "finals": item["finals"]},
                  "final_answer_count": len(item["finals"]),
                  "head_sitelinks": snapshot["links"].get(item["head"])}
        variants = {"a": (p["a"], item["bridge_names"][0], item["bridge_names"]),
                    **{v: (p[v], item["final_names"][0], item["final_names"]) for v in ("b", "composed", "oracle")}}
        for variant, (prompt, target, gold) in variants.items():
            records.append(PromptRecord(
                id=f"{episode}.{variant}", domain="factual_composition", prompt=prompt, split=split_of[group],
                source_type="constructed_from_wikidata", source_name="Wikidata snapshot (CC0)",
                prompt_type="question", difficulty=item["composition"], language="en", target=target,
                license="CC0-1.0", capability="parametric_two_hop_composition", task=variant,
                metadata={**shared, "variant": variant, "gold_aliases": gold}))
    validate_linked_records(records)
    reference = [r for r in records if r.task == "a"]
    sizes = Counter(groups)
    audit = {"benchmark_id": BENCHMARK_ID, "episodes": len(items), "excluded": dict(excluded), "seed": seed,
             "fractions": fractions, "components": len(sizes),
             "largest_components": sorted(sizes.values(), reverse=True)[:5],
             "episodes_per_split": dict(Counter(r.split for r in reference)),
             "episodes_per_composition": dict(Counter(r.metadata["template_id"] for r in reference)),
             "multi_answer_episodes": sum(r.metadata["final_answer_count"] > 1 for r in reference),
             "largest_margin": LARGEST_MARGIN, "min_alias_chars": MIN_ALIAS_CHARS}
    return records, audit


def build_dataset(snapshot_dir, output_dir, *, seed=2027):
    if output_dir.exists():
        raise FileExistsError(f"Dataset directory already exists: {output_dir}")
    manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("Snapshot is not complete")
    records, audit = build_records(load_snapshot(snapshot_dir), seed=seed)
    config = {"builder": BENCHMARK_ID, "seed": seed, "snapshot": str(snapshot_dir.resolve())}
    with RunArtifacts(output_dir, REPO_ROOT, config, run_kind="geography_composition_dataset",
                      snapshot={"manifest": file_fingerprint(snapshot_dir / "manifest.json"),
                                "files": manifest.get("file_sha256"), "fetched_at": manifest.get("finished_at")}) as run:
        with (output_dir / "records.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(asdict(record), ensure_ascii=False, allow_nan=False) + "\n")
        run.write_json("audit.json", audit)
        run.complete(["# Geography two-hop benchmark (closed-book)", "", "Status: complete; no model inference.",
            f"Episodes {audit['episodes']}; excluded {audit['excluded']}.",
            f"Episodes per split: {audit['episodes_per_split']}.",
            f"Compositions: {len(audit['episodes_per_composition'])}; multi-answer episodes: {audit['multi_answer_episodes']}.",
            f"Components: {audit['components']} (largest {audit['largest_components']}); split by component.",
            "Variants a/b/composed/oracle; alias-set answers (label + Wikidata aliases, alias_match_v1).",
            "Facts are Wikidata truthy statements at snapshot time; errors there become gold errors.",
            "Model competence is not evaluated here."],
            dataset=file_fingerprint(output_dir / "records.jsonl"), **audit)
    return output_dir / "records.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    path = build_dataset(args.snapshot, args.output_dir, seed=args.seed)
    print((path.parent / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
