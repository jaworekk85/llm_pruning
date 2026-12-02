"""Teacher-forced answer margins against an explicit closed set of alternatives.

For each example, every candidate answer string is scored as a full continuation
of the same formatted prompt (summed token log-probability, nats). The margin is
``log p(gold) - max log p(alternative)``: positive means the gold answer wins the
closed set. This is a dense-model difficulty covariate, not generation accuracy,
and it depends on the chosen candidate set, which callers must define and report.
"""
from __future__ import annotations

from dataclasses import dataclass

from .answer_probes import AnswerExample, _validated, answer_nll

MARGIN_DEFINITION = ("log p(gold) - max log p(alternative), summed answer-token log-probabilities "
                     "(nats, teacher forced) over a caller-defined closed candidate set.")


@dataclass(frozen=True)
class AnswerMargin:
    id: str
    gold_logprob: float
    best_alternative: str
    best_alternative_logprob: float
    margin: float
    candidate_count: int


def answer_margins(loaded, examples, alternatives, *, add_special_tokens, batch_size=8):
    """Return one AnswerMargin per example, in input order.

    ``alternatives`` maps example id to a nonempty sequence of distinct answer
    strings (already carrying the same prefix convention as ``example.answer``)
    that excludes the gold answer.
    """
    examples = _validated(examples)
    if not isinstance(alternatives, dict) or set(alternatives) != {e.id for e in examples}:
        raise ValueError("Provide alternatives for exactly the example ids")
    flat, owners = [], []
    for example in examples:
        options = list(alternatives[example.id])
        if (not options or len(set(options)) != len(options) or example.answer in options
                or any(not isinstance(o, str) or not o.strip() for o in options)):
            raise ValueError(f"Alternatives for {example.id} must be distinct, nonempty and exclude gold")
        for index, answer in enumerate([example.answer, *options]):
            flat.append(AnswerExample(f"{example.id}#{index}", example.prompt, answer, example.label, example.cluster))
            owners.append((example.id, answer, index == 0))
    nll = answer_nll(loaded, flat, add_special_tokens=add_special_tokens, batch_size=batch_size)
    gold, best = {}, {}
    for (owner, answer, is_gold), value in zip(owners, nll, strict=True):
        logprob = -value
        if is_gold:
            gold[owner] = logprob
        elif owner not in best or logprob > best[owner][1]:
            best[owner] = (answer, logprob)
    return [AnswerMargin(e.id, gold[e.id], best[e.id][0], best[e.id][1], gold[e.id] - best[e.id][1],
                         len(alternatives[e.id])) for e in examples]
