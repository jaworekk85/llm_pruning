"""MuSiQue importer on synthetic items, and an alias-set screen + margins on its output."""
import csv
import json
from unittest.mock import patch

from experiments.icml2027.composition_config import CompositionConfig
from experiments.icml2027.import_musique import build_records, import_dataset, step_question
from experiments.icml2027.run_composition_screen import run_screen
from llm_pruning.linked_tasks import staged_record, validate_linked_records

CITIES = ["Avon", "Brill", "Corm", "Dell", "Esk", "Fenn", "Gort", "Hale", "Isle", "Jura", "Kent", "Lune"]


def item(i, city, *, templated=False, final=None, shared_step=None, hop="2hop"):
    first_q = f"Label{i} >> origin" if templated else f"Where was Label{i} founded?"
    paragraphs = [{"idx": 0, "title": f"Label{i}", "paragraph_text": f"Label{i} was founded in {city}.",
                   "is_supporting": True},
                  {"idx": 1, "title": city, "paragraph_text": f"The mayor of {city} is Mayor {city}.",
                   "is_supporting": True}]
    paragraphs += [{"idx": k, "title": f"Noise{k}", "paragraph_text": f"Noise {k} {i}.", "is_supporting": False}
                   for k in range(2, 7)]
    return {"id": f"{hop}__{100 + i}_{200 + i}", "paragraphs": paragraphs,
            "question": f"Who is the mayor of the city where Label{i} was founded?",
            "question_decomposition": [
                {"id": shared_step or 100 + i, "question": first_q, "answer": city, "paragraph_support_idx": 0},
                {"id": 200 + i, "question": "Who is the mayor of #1?", "answer": final or f"Mayor {city}",
                 "paragraph_support_idx": 1}],
            "answer": final or f"Mayor {city}", "answer_aliases": [f"{city} Mayor"], "answerable": True}


def items():
    out = [item(i, c, templated=i % 2 == 0) for i, c in enumerate(CITIES)]
    out.append(item(50, "Avon", shared_step=100))           # shares a step with item 0: same component
    out.append(item(51, "Moor", final="Moor"))              # intermediate equals final: excluded
    out.append(item(52, "Nore", hop="3hop1"))               # not 2-hop: excluded
    return out


def test_step_templates():
    assert step_question("Green >> performer") == ("What is the performer of Green?", "relation_template")
    assert step_question(" Who wrote it? ") == ("Who wrote it?", "natural")


def test_importer_shared_context_components_and_exclusions():
    records, audit = build_records(items(), seed=3, distractors=2,
                                   fractions={"discovery": .5, "validation": .25, "test": .25})
    episodes = validate_linked_records(records)
    assert audit["excluded"] == {"intermediate_equals_final": 1, "not_answerable_2hop": 1}
    assert len(episodes) == 13 and set(audit["episodes_per_split"]) == {"discovery", "validation", "test"}
    by_id = {e["a"].metadata["musique_id"]: e for e in episodes.values()}
    first, shared = by_id["2hop__100_200"], by_id["2hop__150_250"]
    assert first["a"].metadata["source_group_id"] == shared["a"].metadata["source_group_id"]
    contexts = {r.prompt.rsplit("Question:", 1)[0] for r in first.values()}
    assert len(contexts) == 1  # every variant sees the same passages
    context = contexts.pop()
    assert "Label0 was founded in Avon." in context and context.count("\n\nNoise") == 2
    assert first["a"].prompt.endswith("Question: What is the origin of Label0?")
    assert first["b"].prompt.endswith("Question: Who is the mayor of Avon?")
    assert first["b"].metadata["gold_aliases"] == ["Mayor Avon", "Avon Mayor"]
    staged = staged_record(first, "Brill")
    assert staged.prompt.endswith("Question: Who is the mayor of Brill?") and context in staged.prompt
    again, _ = build_records(items(), seed=3, distractors=2,
                             fractions={"discovery": .5, "validation": .25, "test": .25})
    assert [r.prompt for r in again] == [r.prompt for r in records]


def test_musique_screen_and_margins_run(tmp_path, tiny_loaded):
    source = tmp_path / "musique.jsonl"
    source.write_text("\n".join(json.dumps(x) for x in items()) + "\n", encoding="utf-8")
    path = import_dataset(source, tmp_path / "data", seed=3, expected_sha256=None)
    config = CompositionConfig("musique_screen", path, "offline-random", fixture_run=True,
        prompt_policy="plain_short_v1", max_new_tokens=3, retained_fractions=(1., .5),
        calibration_modes=("composed",), calibration_seeds=(7,), calibration_token_budget=256, bootstrap_samples=20)
    with patch("experiments.icml2027.run_composition_screen.load_model", return_value=tiny_loaded):
        output = run_screen(config, tmp_path / "results")
    assert json.loads((output / "manifest.json").read_text())["status"] == "complete"
    from experiments.icml2027.compute_composition_margins import run_margins
    with patch("experiments.icml2027.compute_composition_margins.load_model", return_value=tiny_loaded):
        margins = run_margins(config, "musique_margins", tmp_path / "results")
    with (margins / "margins.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["variant"] for r in rows} == {"a", "b", "composed", "oracle"}
    assert all(int(r["candidate_count"]) > 0 for r in rows)
