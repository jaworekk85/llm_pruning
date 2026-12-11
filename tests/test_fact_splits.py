"""Generic component splits and the Compositional Celebrities importer on synthetic items."""
import pytest

from experiments.icml2027.import_compositional_celebrities import build_records
from llm_pruning.fact_splits import connected_components, stratified_component_splits
from llm_pruning.linked_tasks import decision, staged_record


def test_components_join_shared_nodes_and_splits_keep_components_whole():
    groups = connected_components([["a", "x"], ["b"], ["x", "c"], ["c"], ["d"]], prefix="g")
    assert groups == ["g0000", "g0001", "g0000", "g0000", "g0002"]
    split_of = stratified_component_splits(groups, ["s"] * 5, 1, {"discovery": .5, "validation": .25, "test": .25})
    assert set(split_of) == {"g0000", "g0001", "g0002"} and split_of["g0000"] == "discovery"
    assert split_of == stratified_component_splits(groups, ["s"] * 5, 1, {"discovery": .5, "validation": .25, "test": .25})
    with pytest.raises(ValueError):
        connected_components([[]])
    with pytest.raises(ValueError):
        stratified_component_splits(groups, ["s"] * 5, 1, {"discovery": 1.})


def item(person_id, person, country, capital, category="birthplace_capital", q2=None):
    return {"Q1": f"What is the birthplace (country only) of {person}?", "A1": [country],
            "Q2": q2 or f"What is the capital of {country}?", "A2": [capital], "Answer": [capital],
            "Question": f"What is the capital of the birthplace of {person}?", "category": category,
            "person": person, "person_id": person_id}


def test_celebrities_importer_components_exclusions_and_oracle():
    items = [item(i, f"Person {i}", country, capital) for i, (country, capital) in enumerate(
        [("Chile", "Santiago"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Kenya", "Nairobi"),
         ("Japan", "Tokyo"), ("Ghana", "Accra"), ("Fiji", "Suva"), ("Cuba", "Havana")])]
    items.append(item(20, "Person 20", "Chad", "$"))
    items.append(item(21, "Person 21", "Mali", "Bamako", q2="What is the capital city?"))
    records, audit = build_records(items, seed=4, fractions={"discovery": .5, "validation": .25, "test": .25})
    assert audit["excluded"] == {"unscorable_answer": 1, "bridge_not_once_in_q2": 1} and audit["episodes"] == 8
    by_id = {r.id: r for r in records}
    assert by_id["celebrities.00000.a"].metadata["source_group_id"] == by_id["celebrities.00002.a"].metadata["source_group_id"]
    assert by_id["celebrities.00000.oracle"].prompt == ("Person 0 was born in Chile. "
                                                       "What is the capital of the birthplace of Person 0?")
    episode = {r.task: r for r in records if r.metadata["episode_id"] == "celebrities.00001"}
    assert staged_record(episode, "Chile").prompt == "What is the capital of Chile?"
    assert decision(episode["composed"], "Lima.")["correct"]
