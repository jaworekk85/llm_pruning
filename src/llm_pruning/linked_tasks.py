"""Linked QA episodes on the existing PromptRecord metadata contract.

``metadata.answer_type`` is ``integer`` (default; strict integer parser) or
``alias_set`` (free text; ``gold_aliases`` for the record's own target and
``intermediate_aliases`` for the bridge, scored by ``alias_answers.alias_match``).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from string import Formatter

from .alias_answers import alias_match, extract_short_answer, normalize_answer, validate_aliases
from .prompt_records import PromptRecord
from .short_answers import parse_integer
from .targets import validate_split_isolation


STATIC_VARIANTS = ("a", "b", "composed", "oracle")
ALL_VARIANTS = (*STATIC_VARIANTS, "staged")
ANSWER_TYPES = ("integer", "alias_set")


def answer_type(record: PromptRecord) -> str:
    value = record.metadata.get("answer_type", "integer")
    if value not in ANSWER_TYPES:
        raise ValueError(f"{record.id}: unknown answer_type {value!r}")
    return value


def _same_answer(kind, left, right):
    if kind == "integer":
        return parse_integer(left) == parse_integer(right)
    return normalize_answer(left) == normalize_answer(right)


def _check_answers(record):
    metadata = record.metadata
    if answer_type(record) == "integer":
        if parse_integer(record.target) is None or parse_integer(metadata["gold_intermediate"]) is None:
            raise ValueError(f"{record.id}: integer gold answers required")
        return
    for key, gold in (("gold_aliases", record.target), ("intermediate_aliases", metadata["gold_intermediate"])):
        aliases = validate_aliases(metadata.get(key))
        if not isinstance(gold, str) or gold not in aliases:
            raise ValueError(f"{record.id}: {key} must contain its gold answer")


def validate_linked_records(records: list[PromptRecord]) -> dict[str, dict[str, PromptRecord]]:
    """Audit the entire dataset before selection, including group leakage and completeness."""
    if not records:
        raise ValueError("Linked dataset is empty")
    validate_split_isolation(records)
    episodes = defaultdict(dict)
    group_splits = {}
    for record in records:
        metadata = record.metadata
        for key in ("episode_id", "source_group_id", "fact_group_id", "variant", "knowledge_scope",
                    "dataset_role", "staged_b_template", "gold_intermediate"):
            if not isinstance(metadata.get(key), str) or not metadata[key].strip():
                raise ValueError(f"{record.id}: missing nonempty metadata.{key}")
        if metadata["variant"] not in STATIC_VARIANTS:
            raise ValueError(f"{record.id}: unexpected static variant")
        if metadata["knowledge_scope"] not in {"context_supplied", "parametric_recall"}:
            raise ValueError("Unknown knowledge_scope")
        if metadata["dataset_role"] not in {"engineering_fixture", "controlled_benchmark", "imported_benchmark"}:
            raise ValueError("Unknown dataset_role")
        _check_answers(record)
        fields = [field for _, field, _, _ in Formatter().parse(metadata["staged_b_template"]) if field is not None]
        if fields != ["intermediate"] or "{intermediate}" not in metadata["staged_b_template"]:
            raise ValueError("staged_b_template must have exactly one plain {intermediate} placeholder")
        for key in ("episode_id", "source_group_id", "fact_group_id"):
            identity = (key, metadata[key])
            if identity in group_splits and group_splits[identity] != record.split:
                raise ValueError(f"Group split leakage: {key}={metadata[key]}")
            group_splits[identity] = record.split
        episode = episodes[metadata["episode_id"]]
        if metadata["variant"] in episode:
            raise ValueError("Duplicate episode variant")
        episode[metadata["variant"]] = record
    for episode_id, episode in episodes.items():
        if set(episode) != set(STATIC_VARIANTS):
            raise ValueError(f"Incomplete episode: {episode_id}")
        a = episode["a"]
        kind = answer_type(a)
        shared = ["source_group_id", "fact_group_id", "knowledge_scope", "dataset_role",
                  "gold_intermediate", "staged_b_template"] + (["intermediate_aliases"] if kind == "alias_set" else [])
        for record in episode.values():
            if record.split != a.split or answer_type(record) != kind or any(
                    record.metadata.get(k) != a.metadata.get(k) for k in shared):
                raise ValueError("Inconsistent episode metadata")
        if not _same_answer(kind, a.target, a.metadata["gold_intermediate"]):
            raise ValueError("A target must equal gold_intermediate")
        if kind == "alias_set" and list(a.metadata["gold_aliases"]) != list(a.metadata["intermediate_aliases"]):
            raise ValueError("A gold_aliases must equal intermediate_aliases")
        finals = [episode[v] for v in ("b", "composed", "oracle")]
        if any(not _same_answer(kind, r.target, finals[0].target) for r in finals) or (
                kind == "alias_set" and any(list(r.metadata["gold_aliases"]) != list(finals[0].metadata["gold_aliases"])
                                            for r in finals)):
            raise ValueError("B/composed/oracle must share the final target")
        if episode["b"].prompt != a.metadata["staged_b_template"].format(intermediate=a.metadata["gold_intermediate"]):
            raise ValueError("B prompt must be staged template with the gold intermediate")
    return dict(episodes)


def staged_record(episode: dict[str, PromptRecord], prediction) -> PromptRecord:
    b = episode["b"]
    if answer_type(b) == "integer" and type(prediction) is not int:
        raise ValueError("Staged input must be a parsed integer")
    if answer_type(b) == "alias_set" and (not isinstance(prediction, str) or not prediction.strip()):
        raise ValueError("Staged input must be nonempty extracted answer text")
    return replace(b, id=b.id + ".staged", prompt=b.metadata["staged_b_template"].format(intermediate=str(prediction)),
                   metadata={**b.metadata, "variant": "staged"})


def stage_placeholder(record: PromptRecord):
    """Never-submitted staged input for an episode whose A answer was malformed."""
    return 0 if answer_type(record) == "integer" else "<malformed>"


def decision(record: PromptRecord, output: str, *, malformed_stage: bool = False) -> dict:
    if answer_type(record) == "alias_set":
        prediction = None if malformed_stage else extract_short_answer(output)
        aliases = record.metadata["gold_aliases"]
        valid = prediction is not None
        return {"record_id": record.id, "episode_id": record.metadata["episode_id"],
                "source_group_id": record.metadata["source_group_id"], "variant": record.metadata["variant"],
                "knowledge_scope": record.metadata["knowledge_scope"], "split": record.split,
                "prompt": record.prompt, "target": record.target, "output": output,
                "prediction": prediction, "valid": valid, "correct": valid and alias_match(output, aliases),
                "status": "invalid_intermediate" if malformed_stage else ("valid" if valid else "malformed"),
                # SOCRATES-style flag: a composed answer that names the bridge is not latent composition.
                "mentions_intermediate": valid and alias_match(output, record.metadata["intermediate_aliases"])}
    prediction = None if malformed_stage else parse_integer(output)
    return {"record_id": record.id, "episode_id": record.metadata["episode_id"],
            "source_group_id": record.metadata["source_group_id"], "variant": record.metadata["variant"],
            "knowledge_scope": record.metadata["knowledge_scope"], "split": record.split,
            "prompt": record.prompt, "target": record.target, "output": output,
            "prediction": prediction, "valid": prediction is not None,
            "correct": prediction is not None and prediction == parse_integer(record.target),
            "status": "invalid_intermediate" if malformed_stage else ("valid" if prediction is not None else "malformed")}
