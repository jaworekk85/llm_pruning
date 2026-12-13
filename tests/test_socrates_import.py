"""Alias-set answers, the SOCRATES importer on a synthetic table, and an alias-set screen."""
import csv
import json
from unittest.mock import patch

import pytest

from experiments.icml2027.composition_config import CompositionConfig
from experiments.icml2027.import_socrates import build_records, import_dataset
from experiments.icml2027.run_composition_screen import run_screen
from llm_pruning.alias_answers import alias_match, extract_short_answer, normalize_answer
from llm_pruning.linked_tasks import decision, stage_placeholder, staged_record, validate_linked_records

YEARS = {"Alpha": "1901", "Beta": "1902", "Gamma": "1903", "Delta": "1904", "Eps": "1905", "Zeta": "1906",
         "Eta": "1907", "Theta": "1908", "Iota": "1909", "Kappa": "1910", "Lambda": "1911", "Mu": "1912"}


def row(uid, e1, e2, e3, *, r2="year-prize", e2_qid="", e3_aliases=None, bridge_type="year"):
    r1_template, r2_template = "The year {} was founded is", "In {}, the prize went to"
    mu = f"the year {e1} was founded"
    return {
        "uid": str(uid), "category": f"found-{r2}", "rough_category": "x", "tid": "1", "e1.value": e1,
        "e1.wikidata_qid": f"Q{e1}", "e1.aliases": f"(('{e1}',),)", "e2.value": e2, "e2.wikidata_qid": e2_qid,
        "e2.aliases": f"(('{e2}',),)", "e2.rough_category": bridge_type, "e3.value": e3, "e3.wikidata_qid": "",
        "e3.aliases": repr(((e3, *(e3_aliases or ())),)), "r1.category": "found-year", "r1.template": r1_template,
        "r2.category": r2, "r2.template": r2_template, "mu.value": mu,
        "r1(e1).blank.prompt": r1_template.format(e1) + " ___", "r2(e2).blank.prompt": r2_template.format(e2) + " ___",
        "r2(r1(e1)).blank.prompt": r2_template.format(mu) + " ___",
        "r2(e2.null).blank.prompt": r2_template.format("the year") + " ___",
        "r2(r1(e1.null)).blank.prompt": r2_template.format("the year the thing was founded") + " ___",
    }


def table():
    rows = [row(i, e1, year, f"Winner {year}") for i, (e1, year) in enumerate(YEARS.items())]
    # Same second-hop fact with and without a QID joins one component (no prompt leakage).
    rows.append(row(100, "Omega", "1901", "Winner 1901", e2_qid="1901"))
    # Same second-hop question, different non-alias winners: excluded as ambiguous.
    rows.append(row(101, "Sigma", "1950", "Ann Smith"))
    rows.append(row(102, "Tau", "1950", "Bob Jones"))
    # Alias of one another: kept.
    rows.append(row(103, "Phi", "1960", "Jo Doe", e3_aliases=("Joanna Doe",)))
    rows.append(row(104, "Chi", "1960", "Joanna Doe", e3_aliases=("Jo Doe",)))
    return rows


def test_alias_normalization_whole_words_and_first_line():
    assert normalize_answer("  The Société Générale, Inc.!") == "societe generale inc"
    assert alias_match("St. Moritz.\nOther text", ["St. Moritz"])
    assert alias_match("It was the city of Turin", ["Turin"])
    assert not alias_match("Turino", ["Turin"]) and not alias_match("", ["Turin"])
    assert not alias_match("Paris\nTurin", ["Turin"])
    assert extract_short_answer(' "2022." ') == "2022" and extract_short_answer("___\n") is None
    with pytest.raises(ValueError):
        alias_match("x", [])


def test_importer_components_ambiguity_aliases_and_oracle():
    records, audit = build_records(table(), seed=3, fractions={"discovery": .5, "validation": .25, "test": .25})
    episodes = validate_linked_records(records)
    assert audit["excluded"] == {"multi_answer_second_hop": 2} and len(episodes) == 15
    by_uid = {e["a"].metadata["socrates_uid"]: e for e in episodes.values()}
    assert by_uid["100"]["a"].metadata["source_group_id"] == by_uid["0"]["a"].metadata["source_group_id"]
    assert by_uid["103"]["a"].split == by_uid["104"]["a"].split
    oracle = by_uid["0"]["oracle"].prompt
    assert oracle == "In the year Alpha was founded (1901), the prize went to ___"
    assert by_uid["103"]["b"].metadata["gold_aliases"] == ["Jo Doe", "Joanna Doe"]
    assert set(audit["episodes_per_split"]) == {"discovery", "validation", "test"}
    staged = staged_record(by_uid["0"], "1903")
    assert staged.prompt == "In 1903, the prize went to ___" and staged.metadata["variant"] == "staged"
    row = decision(by_uid["0"]["composed"], "1901, Winner 1901")
    assert row["correct"] and row["mentions_intermediate"]
    assert decision(by_uid["0"]["a"], "")["status"] == "malformed"
    assert stage_placeholder(by_uid["0"]["a"]) == "<malformed>"
    with pytest.raises(ValueError):
        staged_record(by_uid["0"], 1903)


def test_alias_set_screen_runs_with_blank_policy(tmp_path, tiny_loaded):
    source = tmp_path / "socrates.csv"
    rows = table()
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path = import_dataset(source, tmp_path / "data", seed=3, expected_sha256=None)
    config = CompositionConfig("socrates_screen", path, "offline-random", fixture_run=True,
        knowledge_scope="parametric_recall", prompt_policy="plain_blank_v1", max_new_tokens=3,
        retained_fractions=(1., .5), calibration_modes=("composed",), calibration_seeds=(7,),
        calibration_token_budget=48, bootstrap_samples=20)
    with patch("experiments.icml2027.run_composition_screen.load_model", return_value=tiny_loaded):
        output = run_screen(config, tmp_path / "results")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["prompt_protocol"]["parser"] == "alias_match_v1"
    with (output / "decisions.csv").open(newline="", encoding="utf-8") as handle:
        decisions = list(csv.DictReader(handle))
    assert {d["variant"] for d in decisions} == {"a", "b", "composed", "oracle", "staged"}
    assert "mentions_intermediate" in decisions[0]
    from experiments.icml2027.analyze_composition_margins import run_analysis
    from experiments.icml2027.compute_composition_margins import run_margins
    with patch("experiments.icml2027.compute_composition_margins.load_model", return_value=tiny_loaded):
        margins = run_margins(config, "socrates_margins", tmp_path / "results")
    with (margins / "margins.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["variant"] for r in rows} == {"a", "b", "composed", "oracle"}
    assert all(int(r["candidate_count"]) > 0 and r["best_alternative"] != r["gold"] for r in rows)
    assert "Alias-set answers" in (margins / "summary.md").read_text()
    analysis = run_analysis(margins, output, "socrates_margin_analysis", tmp_path / "results")
    assert json.loads((analysis / "manifest.json").read_text())["status"] == "complete"


def test_include_template_ids_filters_evaluation_and_calibration(tmp_path):
    from dataclasses import replace
    from experiments.icml2027.run_composition_screen import preflight
    source = tmp_path / "socrates.csv"
    rows = table()
    for row in rows[::2]:
        row["category"] = "other-type"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path = import_dataset(source, tmp_path / "data", seed=3, expected_sha256=None)
    config = CompositionConfig("f", path, "offline-random", fixture_run=True, knowledge_scope="parametric_recall",
                               prompt_policy="plain_blank_v1", split="discovery", retained_fractions=(1.,))
    full, _ = preflight(config)
    selected, discovery = preflight(replace(config, include_template_ids=("found-year-prize",)))
    assert {e["a"].metadata["template_id"] for e in [*selected.values(), *discovery.values()]} == {"found-year-prize"}
    assert len(selected) < len(full)
    with pytest.raises(ValueError):
        preflight(replace(config, include_template_ids=("missing",)))
