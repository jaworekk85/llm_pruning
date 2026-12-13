"""Teacher-forced answer margins against an explicit closed set of alternatives.

For each example, every candidate answer string is scored as a full continuation
of the same formatted prompt (summed token log-probability, nats). The margin is
``log p(gold) - max log p(alternative)``: positive means the gold answer wins the
closed set. This is a dense-model difficulty covariate, not generation accuracy,
and it depends on the chosen candidate set, which callers must define and report.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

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


@torch.inference_mode()
def shared_prompt_nll(loaded, prompt, answers, *, add_special_tokens, batch_size=64):
    """Summed NLL of each answer continuing one prompt, encoding the prompt once.

    Equivalent to ``answer_nll`` on (prompt, answer) pairs, but the prompt's KV cache
    is reused for every candidate, so large closed sets stay cheap. The prompt must
    tokenize as an exact prefix of every prompt + answer (no boundary merges).
    """
    if loaded.model.training:
        raise ValueError("Answer scoring requires an eval model")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    answers = list(answers)
    if not isinstance(prompt, str) or not prompt.strip() or not answers or any(
            not isinstance(a, str) or not a.strip() for a in answers):
        raise ValueError("Provide a nonempty prompt and nonempty answer strings")
    tokenizer = loaded.tokenizer
    prefix = tokenizer(prompt, add_special_tokens=add_special_tokens)["input_ids"]
    tails = []
    for answer in answers:
        full = tokenizer(prompt + answer, add_special_tokens=add_special_tokens)["input_ids"]
        if not prefix or len(full) <= len(prefix) or full[:len(prefix)] != prefix:
            raise ValueError(f"Unstable prompt/answer token boundary for answer {answer!r}")
        tails.append(full[len(prefix):])
    limit = getattr(loaded.model.config, "max_position_embeddings", None)
    if limit is not None and len(prefix) + max(map(len, tails)) > limit:
        raise ValueError("Prompt plus answer exceeds model context; truncation is forbidden")
    device = loaded.device
    out = loaded.model(input_ids=torch.tensor([prefix], device=device), use_cache=True)
    first = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
    cache, length = out.past_key_values, len(prefix)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    values = []
    for start in range(0, len(tails), batch_size):
        chunk = tails[start:start + batch_size]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), pad, dtype=torch.long, device=device)
        real = torch.zeros((len(chunk), width), dtype=torch.bool, device=device)
        for row, tail in enumerate(chunk):
            ids[row, :len(tail)] = torch.tensor(tail, device=device)
            real[row, :len(tail)] = True
        total = first[ids[:, 0]].double()
        if width > 1:
            batch_cache = copy.deepcopy(cache)
            batch_cache.batch_repeat_interleave(len(chunk))
            attention = torch.cat([torch.ones((len(chunk), length), dtype=torch.long, device=device),
                                   real.long()], dim=1)
            positions = (length + torch.arange(width, device=device)).expand(len(chunk), -1)
            logits = loaded.model(input_ids=ids[:, :-1], attention_mask=attention[:, :-1],
                                  position_ids=positions[:, :-1], past_key_values=batch_cache,
                                  use_cache=True).logits
            token = torch.log_softmax(logits.float(), dim=-1).gather(2, ids[:, 1:, None]).squeeze(2)
            total = total + (token.double() * real[:, 1:]).sum(dim=1)
        if not torch.isfinite(total).all():
            raise ValueError("Non-finite answer likelihood")
        values.extend((-total).cpu().tolist())
    return values


@dataclass(frozen=True)
class AliasMargin:
    best_gold: str
    gold_logprob: float
    best_alternative: str
    best_alternative_logprob: float
    margin: float
    candidate_count: int


def alias_set_margin(loaded, prompt, golds, alternatives, *, add_special_tokens, batch_size=64):
    """Margin for answers with several accepted strings: max gold log p minus max alternative log p.

    ``golds`` are the accepted surface forms (aliases) and ``alternatives`` a closed set of
    wrong answers, both with the caller's prefix convention; the two sets must be disjoint.
    """
    golds, alternatives = list(dict.fromkeys(golds)), list(dict.fromkeys(alternatives))
    if not golds or not alternatives or set(golds) & set(alternatives):
        raise ValueError("Golds and alternatives must be nonempty and disjoint")
    nll = shared_prompt_nll(loaded, prompt, [*golds, *alternatives], add_special_tokens=add_special_tokens,
                            batch_size=batch_size)
    gold = min(range(len(golds)), key=lambda i: nll[i])
    best = min(range(len(golds), len(nll)), key=lambda i: nll[i])
    return AliasMargin(golds[gold], -nll[gold], alternatives[best - len(golds)], -nll[best],
                       nll[best] - nll[gold], len(alternatives))
