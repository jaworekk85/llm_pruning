"""Single-component causal probes for free-form (short) answers and contrast rankings.

The measurement is teacher-forced: the summed negative log-likelihood (nats) of
the gold answer tokens after a formatted prompt. A component's effect is its
masked NLL minus the unmasked NLL on the same example (positive = damage). This
is a continuous discovery signal; it is not generation accuracy, and effects of
single components need not add up. Use discovery data only for selection.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import torch

from .component_masks import ComponentMask
from .token_regions import tokenize_prompt_answers


EFFECT_DEFINITION = ("Masked minus unmasked summed gold-answer NLL in nats (teacher forced); "
                     "positive means damage. Label means average source clusters equally.")
REFERENCE_AGGREGATES = {"max", "mean"}


@dataclass(frozen=True)
class AnswerExample:
    """A formatted prompt, its exact gold continuation, a task label and a cluster."""

    id: str
    prompt: str
    answer: str
    label: str
    cluster: str

    def __post_init__(self):
        for field in ("id", "prompt", "answer", "label", "cluster"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"AnswerExample.{field} must be a nonempty string")


def _validated(examples):
    examples = list(examples)
    if not examples or any(not isinstance(example, AnswerExample) for example in examples):
        raise ValueError("Provide a nonempty list of AnswerExample")
    if len({example.id for example in examples}) != len(examples):
        raise ValueError("AnswerExample ids must be unique")
    return examples


@torch.inference_mode()
def answer_nll(loaded, examples, *, add_special_tokens, batch_size=8):
    """Summed gold-answer NLL per example, in input order; no truncation."""
    examples = _validated(examples)
    if loaded.model.training:
        raise ValueError("Answer probes require an eval model")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    limit = getattr(loaded.model.config, "max_position_embeddings", None)
    values = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        inputs, regions = tokenize_prompt_answers(
            loaded.tokenizer, [e.prompt for e in chunk], [e.answer for e in chunk], loaded.device,
            add_special_tokens=add_special_tokens,
        )
        if limit is not None and inputs["input_ids"].shape[1] > limit:
            raise ValueError("Prompt plus answer exceeds model context; truncation is forbidden")
        logits = loaded.model(**inputs, use_cache=False).logits[:, :-1]
        targets = inputs["input_ids"][:, 1:]
        rows, positions = regions["answer"][:, 1:].nonzero(as_tuple=True)
        log_probs = torch.log_softmax(logits[rows, positions].float(), dim=-1)
        token_nll = -log_probs.gather(1, targets[rows, positions][:, None]).squeeze(1)
        totals = torch.zeros(len(chunk), dtype=torch.float64, device=token_nll.device)
        totals.index_add_(0, rows, token_nll.double())
        if not torch.isfinite(totals).all():
            raise ValueError("Non-finite answer likelihood")
        values.extend(totals.cpu().tolist())
    return values


def probe_answer_components(loaded, registry, examples, components, *, add_special_tokens, batch_size=8, progress=None):
    """Mask each component separately; return ``(baseline_nll, {component: deltas})``."""
    examples = _validated(examples)
    specs = [registry.resolve(value) for value in components]
    if not specs or len({spec.component_id for spec in specs}) != len(specs):
        raise ValueError("Components must be nonempty and unique")
    kwargs = {"add_special_tokens": add_special_tokens, "batch_size": batch_size}
    baseline = answer_nll(loaded, examples, **kwargs)
    deltas = {}
    for index, spec in enumerate(specs):
        with ComponentMask(registry, [spec.component_id]):
            masked = answer_nll(loaded, examples, **kwargs)
        deltas[str(spec.component_id)] = [value - base for value, base in zip(masked, baseline, strict=True)]
        if progress is not None:
            progress(index + 1, len(specs))
    return baseline, deltas


def _label_means(examples, values):
    by_label = defaultdict(lambda: defaultdict(list))
    for example, value in zip(examples, values, strict=True):
        by_label[example.label][example.cluster].append(value)
    return {label: (sum(sum(v) / len(v) for v in clusters.values()) / len(clusters), len(clusters))
            for label, clusters in by_label.items()}


def rank_component_effects(examples, deltas, *, target_labels, reference_labels=(), reference_weight=1.0,
                           reference_aggregate="max"):
    """Rank components by target damage minus weighted reference damage.

    ``score = mean(target label effects) - reference_weight * agg(reference label
    effects)``; with ``agg="max"`` a component must hurt the target more than its
    worst-hit reference. Ties keep the input order of ``deltas``.
    """
    examples = _validated(examples)
    labels = {example.label for example in examples}
    target_labels, reference_labels = tuple(target_labels), tuple(reference_labels)
    if not target_labels or len(set(target_labels)) != len(target_labels) or len(set(reference_labels)) != len(reference_labels):
        raise ValueError("Target labels must be nonempty; labels must be unique")
    if set(target_labels) & set(reference_labels) or (set(target_labels) | set(reference_labels)) - labels:
        raise ValueError("Target/reference labels must be disjoint and present in the examples")
    if reference_aggregate not in REFERENCE_AGGREGATES:
        raise ValueError(f"reference_aggregate must be one of {sorted(REFERENCE_AGGREGATES)}")
    if type(reference_weight) not in (int, float) or not math.isfinite(reference_weight) or reference_weight < 0:
        raise ValueError("reference_weight must be finite and nonnegative")
    if not deltas:
        raise ValueError("No component effects to rank")
    rows = []
    for order, (component, values) in enumerate(deltas.items()):
        if len(values) != len(examples) or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Effects for {component} must be finite and match the examples")
        means = _label_means(examples, values)
        target = sum(means[label][0] for label in target_labels) / len(target_labels)
        reference = 0.
        if reference_labels:
            values_by_ref = [means[label][0] for label in reference_labels]
            reference = max(values_by_ref) if reference_aggregate == "max" else sum(values_by_ref) / len(values_by_ref)
        rows.append({"component": component, "score": target - reference_weight * reference,
                     "target_effect": target, "reference_effect": reference if reference_labels else None,
                     "label_effects": {label: means[label][0] for label in sorted(means)},
                     "label_clusters": {label: means[label][1] for label in sorted(means)}, "_order": order})
    rows.sort(key=lambda row: (-row["score"], row["_order"]))
    for rank, row in enumerate(rows, start=1):
        row.pop("_order")
        row["rank"] = rank
    return rows


def select_top_components(ranking, top_k, *, positive_only=False):
    """First ``top_k`` ranked IDs; ``positive_only`` drops nonpositive scores."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    rows = [row for row in ranking if not positive_only or row["score"] > 0]
    return [row["component"] for row in rows[:top_k]]
