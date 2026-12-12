"""Geography two-hop builder on a synthetic Wikidata-shaped snapshot (no network)."""
import json

from experiments.icml2027.build_geography_composition import build_dataset, build_records, load_snapshot
from llm_pruning.linked_tasks import decision, staged_record, validate_linked_records

E = "http://www.wikidata.org/entity/"
LABELS = {"Q1": "Hungary", "Q2": "Budapest", "Q3": "Danube", "Q4": "Lake Balaton", "Q5": "Europe",
          "Q6": "forint", "Q7": "Hungarian", "Q8": "Kékes", "Q9": "Mátra", "Q10": "Black Sea",
          "Q11": "Romania", "Q12": "Bucharest", "Q13": "Romanian leu", "Q14": "Romanian", "Q15": "Debrecen",
          "Q16": "Bulgaria", "Q17": "Sofia", "Q18": "Asia", "Q19": "Moldova", "Q20": "Chișinău"}
PAIRS = {
    "country_capital": [("Q1", "Q2"), ("Q11", "Q12"), ("Q16", "Q17"), ("Q19", "Q20")],
    "country_continent": [("Q1", "Q5"), ("Q11", "Q5"), ("Q16", "Q5"), ("Q19", "Q5")],
    "country_currency": [("Q1", "Q6"), ("Q11", "Q13"), ("Q19", "Q13")],
    "country_language": [("Q1", "Q7"), ("Q11", "Q14"), ("Q19", "Q14")],
    "country_highest_point": [("Q1", "Q8")], "mountain_range": [("Q8", "Q9")],
    "country_water": [("Q11", "Q10"), ("Q16", "Q10")],
    "city_country": [("Q2", "Q1"), ("Q15", "Q1"), ("Q12", "Q11"), *((f"Q{q}", "Q1") for q in range(30, 35))], "city_water": [], "capital_water": [("Q2", "Q3")],
    "lake_country": [("Q4", "Q1")], "river_country": [("Q3", "Q1"), ("Q3", "Q11")], "river_mouth": [("Q3", "Q10")],
    "mountain_country": [], "island_country": [],
    "country_borders": [("Q1", "Q11"), ("Q11", "Q1"), ("Q11", "Q16"), ("Q11", "Q19"), ("Q11", "Q99")],
}
LABELS.update({f"Q{q}": f"Town{q}" for q in range(30, 35)})
POPULATION = {f"Q{q}": 4e5 for q in range(30, 35)}
POPULATION.update({"Q1": 9.6e6, "Q11": 19e6, "Q16": 6.4e6, "Q19": 2.5e6, "Q2": 1.7e6, "Q15": 2e5, "Q12": 1.7e6})


def write_snapshot(directory):
    directory.mkdir()

    def dump(name, rows):
        (directory / f"{name}.json").write_text(json.dumps({"results": {"bindings": rows}}))

    for name, pairs in PAIRS.items():
        rows = [{"item": {"type": "uri", "value": E + a}, "value": {"type": "uri", "value": E + b}} for a, b in pairs]
        if name == "city_country":
            for row, (city, _) in zip(rows, pairs):
                row["number"] = {"value": str(POPULATION[city])}
        dump(name, rows)
    dump("country_population", [{"item": {"type": "uri", "value": E + q}, "number": {"value": str(v)}}
                                for q, v in POPULATION.items() if q in ("Q1", "Q11", "Q16", "Q19")])
    labels = [{"item": {"type": "uri", "value": E + q}, "label": {"value": v},
               "links": {"value": str(200 - int(q[1:]))}} for q, v in LABELS.items()]
    labels.append({"item": {"type": "uri", "value": E + "Q6"}, "alias": {"value": "Hungarian forint"}})
    dump("labels", labels)
    (directory / "manifest.json").write_text(json.dumps({"status": "complete", "file_sha256": {}}))


def test_geography_builder_compositions_multi_answers_and_exclusions(tmp_path):
    write_snapshot(tmp_path / "snap")
    records, audit = build_records(load_snapshot(tmp_path / "snap"), seed=1,
                                   fractions={"discovery": .5, "validation": .25, "test": .25})
    episodes = validate_linked_records(records)
    by_id = {e["a"].metadata["episode_id"]: e for e in episodes.values()}
    lake = by_id["geo.lake_country_capital.Q4"]
    assert lake["composed"].prompt == "What is the capital of the country where Lake Balaton is located?"
    assert lake["oracle"].prompt.startswith("Lake Balaton is located in Hungary. ")
    assert lake["a"].split == by_id["geo.capital_water.Q1"]["a"].split  # shared fact: capital of Hungary
    assert by_id["geo.lake_country_currency.Q4"]["b"].metadata["gold_aliases"] == ["forint", "Hungarian forint"]
    coast = by_id["geo.river_mouth_coast.Q3"]
    assert coast["composed"].prompt == "Name a country with a coastline on the body of water into which the Danube flows."
    assert set(coast["composed"].metadata["gold_aliases"]) == {"Romania", "Bulgaria"}
    assert decision(coast["composed"], "Bulgaria")["correct"] and decision(coast["composed"], "Romania.")["correct"]
    assert by_id["geo.highest_point_range.Q1"]["b"].prompt == "In which mountain range is Kékes?"
    assert staged_record(by_id["geo.capital_water.Q1"], "Budapest").prompt == (
        "On which river or body of water does Budapest lie?")
    # Budapest is Hungary's capital: city_country_capital for Budapest is excluded; Debrecen is kept.
    assert "geo.city_country_capital.Q2" not in by_id and "geo.city_country_capital.Q15" in by_id
    assert by_id["geo.city_country_borders.Q12"]["b"].prompt == "Name a country that shares a land border with Romania."
    assert set(by_id["geo.city_country_borders.Q12"]["b"].metadata["gold_aliases"]) == {"Hungary", "Bulgaria", "Moldova"}
    assert not any(k.startswith("geo.populous") or "continent" in k for k in by_id)
    hungarian = sorted(k for k in by_id if k.startswith("geo.city_country_currency.") and
                       by_id[k]["a"].target == "Hungary")
    assert hungarian == ["geo.city_country_currency.Q15", "geo.city_country_currency.Q2",
                         "geo.city_country_currency.Q30", "geo.city_country_currency.Q31"]  # cap 4, most linked
    assert audit["excluded"]["cap_per_bridge"] >= 3
    assert "geo.river_country_capital.Q3" not in by_id  # river in two countries: ambiguous first hop
    assert {e["a"].metadata["popularity_bin"] for e in episodes.values()} <= {"low", "mid", "high"}
    assert audit["excluded"]["answer_named_in_head"] >= 1
    path = build_dataset(tmp_path / "snap", tmp_path / "data", seed=1)
    assert path.exists() and json.loads((tmp_path / "data" / "manifest.json").read_text())["status"] == "complete"


def test_echo_aliases_short_aliases_and_head_inside_bridge_are_removed(tmp_path):
    from experiments.icml2027.build_geography_composition import candidates
    write_snapshot(tmp_path / "snap")
    snapshot = load_snapshot(tmp_path / "snap")
    snapshot["aliases"]["Q7"] += ["Hungary", "hu"]  # echo of the bridge, too-short code
    snapshot["labels"]["Q4"] = "Hungary Lake"  # bridge named inside the head
    items, excluded = candidates(snapshot)
    language = [i for i in items if i["composition"] == "city_country_language" and i["bridge"] == "Q1"]
    assert language and all(i["final_names"] == ["Hungarian"] for i in language)
    assert not any(i["head"] == "Q4" for i in items) and excluded["answer_named_in_head"] >= 1
