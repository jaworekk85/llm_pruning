"""Tokenizer-only audit of short-answer prompts: lengths, context fit, answer boundaries.

Loads no model weights. Uses the exact formatting of ``short_answers`` so the
measured lengths are the ones generation and calibration would see.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Iterable, Sequence

from llm_pruning.short_answers import format_short_prompt, is_plain_policy, short_answer_protocol


def length_stats(values: Sequence[int]) -> dict:
    if not values:
        raise ValueError("No lengths to summarize")
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return {"count": len(ordered), "min": ordered[0], "median": statistics.median(ordered),
            "p95": p95, "max": ordered[-1], "total": sum(ordered)}


def _group_key(record, fields):
    values = []
    for field in fields:
        value = getattr(record, field) if field == "split" else record.metadata.get(field)
        values.append(f"{field}={value}")
    return "|".join(values)


def audit_short_prompts(tokenizer, records: Iterable, policy: str, *, context_limit: int | None = None,
                        reserve_tokens: int = 0, group_fields: Sequence[str] = ("split", "variant"),
                        answer_prefix: str | None = None) -> dict:
    """Per-record prompt token lengths plus answer-boundary checks for records with targets.

    ``answer_prefix`` defaults to the one used by teacher-forced answer probes:
    a space for plain prompts and nothing after a chat generation prompt. A boundary
    failure means prompt tokens are not an exact prefix of prompt+answer tokens.
    """
    records = list(records)
    if not records:
        raise ValueError("Provide records to audit")
    protocol = short_answer_protocol(tokenizer, policy)
    special = protocol["add_special_tokens"]
    prefix = (" " if is_plain_policy(policy) else "") if answer_prefix is None else answer_prefix
    rows, groups, pieces = [], defaultdict(list), {}
    boundary_failures = []
    for record in records:
        text = format_short_prompt(record.prompt, tokenizer, policy)
        prompt_ids = tokenizer(text, add_special_tokens=special)["input_ids"]
        row = {"id": record.id, "group": _group_key(record, group_fields), "prompt_tokens": len(prompt_ids)}
        if record.target is not None and record.target.strip():
            answer = prefix + record.target.strip()
            full = tokenizer(text + answer, add_special_tokens=special)["input_ids"]
            if full[:len(prompt_ids)] != prompt_ids or len(full) <= len(prompt_ids):
                boundary_failures.append(record.id)
            else:
                answer_ids = full[len(prompt_ids):]
                row["answer_tokens"] = len(answer_ids)
                pieces.setdefault(answer, [tokenizer.decode([i]) for i in answer_ids])
        rows.append(row)
        groups[row["group"]].append(row["prompt_tokens"])
    longest = max(r["prompt_tokens"] for r in rows)
    answer_counts = [r["answer_tokens"] for r in rows if "answer_tokens" in r]
    multi_char = sorted(a for a, p in pieces.items() if any(len(x.strip()) > 1 for x in p))
    return {
        "protocol": protocol,
        "answer_prefix": prefix,
        "group_fields": list(group_fields),
        "record_count": len(rows),
        "prompt_tokens": length_stats([r["prompt_tokens"] for r in rows]),
        "groups": {name: length_stats(values) for name, values in sorted(groups.items())},
        "context_limit": context_limit,
        "reserve_tokens": reserve_tokens,
        "fits_context": None if context_limit is None else longest + reserve_tokens <= context_limit,
        "answers_checked": len(answer_counts) + len(boundary_failures),
        "answer_tokens": length_stats(answer_counts) if answer_counts else None,
        "boundary_failures": boundary_failures,
        "distinct_answers": len(pieces),
        "answers_with_multi_character_tokens": multi_char,
        "rows": rows,
    }
