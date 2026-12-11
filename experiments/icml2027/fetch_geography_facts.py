"""Fetch a geography fact snapshot from the public Wikidata SPARQL endpoint (CC0 data).

Writes every query and its raw JSON response to a fresh directory, then English labels,
aliases and sitelink counts for every entity seen. ``build_geography_composition.py``
reads only this snapshot, so the dataset is reproducible from it (Wikidata changes).
Only truthy (best-rank) statements; 'country' values are restricted to sovereign states in the builder; cities, mountains and seas use explicit type lists; sovereign states = instance of Q3624078 without a
dissolution date (P576). No personal data is queried.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    sys.path.insert(0, str(path))

from llm_pruning.run_artifacts import RunArtifacts, file_fingerprint

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "llm-pruning-research/0.1 (academic research script; geography fact snapshot)"
STATE = "?item wdt:P31 wd:Q3624078 . FILTER NOT EXISTS { ?item wdt:P576 [] }"  # item is a sovereign state

# Explicit types instead of wdt:P279* recursion (recursive city/mountain/sea queries time out).
CITY_TYPES = "wd:Q515 wd:Q1637706 wd:Q1549591 wd:Q5119 wd:Q200250 wd:Q22865"  # city, million city, big city, capital, metropolis, independent city
MOUNTAIN_TYPES = "wd:Q8502 wd:Q8072 wd:Q169358"  # mountain, volcano, stratovolcano
SEA_TYPES = "wd:Q165 wd:Q9430 wd:Q1322134 wd:Q39594 wd:Q47053 wd:Q204894"  # sea, ocean, gulf, bay, marginal sea, inland sea
CITY = f"?item wdt:P1082 ?number ; wikibase:sitelinks ?links ; wdt:P31 ?type . VALUES ?type {{ {CITY_TYPES} }} FILTER(?number >= 300000 && ?links >= 40)"

# name -> SPARQL; every query returns ?item and ?value (entity IRIs) and optional numbers.
QUERIES = {
    "country_capital": f"SELECT ?item ?value WHERE {{ {STATE} ?item wdt:P36 ?value . }}",
    "country_continent": f"SELECT ?item ?value WHERE {{ {STATE} ?item wdt:P30 ?value . }}",
    "country_currency": f"SELECT ?item ?value WHERE {{ {STATE} ?item wdt:P38 ?value . }}",
    "country_language": f"SELECT ?item ?value WHERE {{ {STATE} ?item wdt:P37 ?value . }}",
    "country_highest_point": f"SELECT ?item ?value WHERE {{ {STATE} ?item wdt:P610 ?value . }}",
    "country_population": f"SELECT ?item ?number WHERE {{ {STATE} ?item wdt:P1082 ?number . }}",
    "country_water": f"""SELECT DISTINCT ?item ?value WHERE {{ {STATE}
        ?item wdt:P206 ?value . ?value wdt:P31 ?type . VALUES ?type {{ {SEA_TYPES} }} }}""",
    "city_country": f"SELECT DISTINCT ?item ?value ?number WHERE {{ {CITY} ?item wdt:P17 ?value . }}",
    "city_water": f"SELECT DISTINCT ?item ?value WHERE {{ {CITY} ?item wdt:P206 ?value . }}",
    "capital_water": f"""SELECT DISTINCT ?item ?value WHERE {{ ?country wdt:P31 wd:Q3624078 .
        FILTER NOT EXISTS {{ ?country wdt:P576 [] }} ?country wdt:P36 ?item . ?item wdt:P206 ?value . }}""",
    "country_borders": f"SELECT ?item ?value WHERE {{ {STATE} ?item wdt:P47 ?value . }}",
    "island_country": """SELECT DISTINCT ?item ?value WHERE {
        ?item wdt:P31 wd:Q23442 ; wdt:P17 ?value ; wikibase:sitelinks ?links . FILTER(?links >= 40) }""",
    "river_country": """SELECT DISTINCT ?item ?value WHERE {
        ?item wdt:P31 wd:Q4022 ; wdt:P17 ?value ; wikibase:sitelinks ?links . FILTER(?links >= 40) }""",
    "lake_country": """SELECT DISTINCT ?item ?value WHERE {
        ?item wdt:P31/wdt:P279* wd:Q23397 ; wdt:P17 ?value ; wikibase:sitelinks ?links . FILTER(?links >= 30) }""",
    "river_mouth": """SELECT DISTINCT ?item ?value WHERE {
        ?item wdt:P31 wd:Q4022 ; wdt:P403 ?value ; wikibase:sitelinks ?links . FILTER(?links >= 40) }""",
    "mountain_range": """SELECT DISTINCT ?item ?value WHERE { ?country wdt:P31 wd:Q3624078 .
        FILTER NOT EXISTS { ?country wdt:P576 [] } ?country wdt:P610 ?item . ?item wdt:P4552 ?value . }""",
    "mountain_country": f"""SELECT DISTINCT ?item ?value WHERE {{
        ?item wdt:P31 ?type ; wdt:P17 ?value ; wikibase:sitelinks ?links . VALUES ?type {{ {MOUNTAIN_TYPES} }}
        FILTER(?links >= 40) }}""",
}

LABELS = """SELECT ?item ?label ?alias ?links WHERE {{ VALUES ?item {{ {values} }}
    OPTIONAL {{ ?item rdfs:label ?label FILTER(LANG(?label) = "en") }}
    OPTIONAL {{ ?item skos:altLabel ?alias FILTER(LANG(?alias) = "en") }}
    OPTIONAL {{ ?item wikibase:sitelinks ?links }} }}"""


def run_query(query, *, retries=3, pause=2.):
    data = urllib.parse.urlencode({"query": query}).encode()
    request = urllib.request.Request(ENDPOINT, data=data, headers={
        "Accept": "application/sparql-results+json", "User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 - retried, then re-raised
            if attempt == retries - 1:
                raise
            time.sleep(pause * (attempt + 1))


def qid(iri):
    return iri.rsplit("/", 1)[-1]


def fetch(output_dir, batch=250):
    config = {"endpoint": ENDPOINT, "seed": 0, "queries": QUERIES, "labels_query": LABELS}
    with RunArtifacts(output_dir, REPO_ROOT, config, run_kind="wikidata_geography_snapshot") as run:
        counts, entities = {}, set()
        for name, query in QUERIES.items():
            result = run_query(query)
            run.write_json(f"{name}.json", result)
            rows = result["results"]["bindings"]
            counts[name] = len(rows)
            for row in rows:
                for key in ("item", "value"):
                    if key in row and row[key]["type"] == "uri" and "/entity/Q" in row[key]["value"]:
                        entities.add(qid(row[key]["value"]))
            time.sleep(1)
        ordered = sorted(entities, key=lambda q: int(q[1:]))
        labels = []
        for start in range(0, len(ordered), batch):
            values = " ".join(f"wd:{q}" for q in ordered[start:start + batch])
            labels.extend(run_query(LABELS.format(values=values))["results"]["bindings"])
            time.sleep(1)
        run.write_json("labels.json", {"head": {"vars": ["item", "label", "alias", "links"]},
                                       "results": {"bindings": labels}})
        files = {name: file_fingerprint(output_dir / f"{name}.json")["sha256"] for name in [*QUERIES, "labels"]}
        run.complete(["# Wikidata geography snapshot", "", "Status: complete.",
                      f"Queries: {len(QUERIES)}; rows: {sum(counts.values())}; entities labelled: {len(ordered)}.",
                      "Raw SPARQL JSON per query plus labels.json; data CC0 (Wikidata).",
                      "Build the dataset with build_geography_composition.py from this directory only."],
                     row_counts=counts, entity_count=len(ordered), file_sha256=files)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    fetch(args.output_dir)
    print((args.output_dir / "summary.md").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
