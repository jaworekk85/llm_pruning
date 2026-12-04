"""Image+text → text models: loading, greedy short answers and teacher-forced answer scores.

Every prompt is one user turn holding one image and one question, formatted with the
processor's own chat template (generation prompt appended). Answer scoring is teacher
forced: summed log-probability of the exact answer string after that prompt; the
prompt tokens must be an exact prefix of prompt+answer, otherwise scoring refuses.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .models import resolve_device, resolve_dtype

SCORE_DEFINITION = ("Summed log-probability (nats) of the exact answer string appended after the "
                    "chat-formatted single-image prompt; teacher forced, no truncation.")


@dataclass(frozen=True)
class LoadedVisionModel:
    model: object
    processor: object
    device: torch.device

    @property
    def tokenizer(self):
        return self.processor.tokenizer


def load_vision_model(model_name, device=None, dtype="auto", revision=None, local_files_only=False):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    resolved = resolve_device(device)
    processor = AutoProcessor.from_pretrained(model_name, revision=revision, local_files_only=local_files_only)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name, dtype=resolve_dtype(dtype, resolved), revision=revision, local_files_only=local_files_only)
    model.to(resolved).eval()
    return LoadedVisionModel(model, processor, resolved)


def format_vision_prompt(processor, question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonempty string")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def _check(loaded, images, questions, batch_size):
    if loaded.model.training:
        raise ValueError("Vision-language evaluation requires an eval model")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not questions or len(images) != len(questions):
        raise ValueError("Provide one image per question (nonempty)")


def _encode(loaded, texts, images, padding_side):
    tokenizer = loaded.tokenizer
    previous, tokenizer.padding_side = tokenizer.padding_side, padding_side
    try:
        batch = loaded.processor(text=list(texts), images=list(images), padding=True, return_tensors="pt")
    finally:
        tokenizer.padding_side = previous
    return batch.to(loaded.device)


@torch.inference_mode()
def generate_vision_answers(loaded, images, questions, *, batch_size=8, max_new_tokens=8):
    """Greedy continuations (decoded, special tokens skipped), in input order."""
    _check(loaded, images, questions, batch_size)
    pad = loaded.tokenizer.pad_token_id
    if pad is None:
        raise ValueError("Tokenizer needs a pad token for batched generation")
    answers = []
    for start in range(0, len(questions), batch_size):
        texts = [format_vision_prompt(loaded.processor, q) for q in questions[start:start + batch_size]]
        batch = _encode(loaded, texts, images[start:start + batch_size], "left")
        output = loaded.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad)
        new = output[:, batch["input_ids"].shape[1]:]
        answers.extend(loaded.tokenizer.batch_decode(new, skip_special_tokens=True))
    return answers


@torch.inference_mode()
def score_vision_answers(loaded, images, questions, answers, *, batch_size=8):
    """Summed answer log-probability per (image, question, answer), in input order."""
    _check(loaded, images, questions, batch_size)
    if len(answers) != len(questions) or any(not isinstance(a, str) or not a for a in answers):
        raise ValueError("Provide one nonempty answer string per question")
    scores = []
    for start in range(0, len(questions), batch_size):
        stop = start + batch_size
        prompts = [format_vision_prompt(loaded.processor, q) for q in questions[start:stop]]
        chunk_images = images[start:stop]
        full = _encode(loaded, [p + a for p, a in zip(prompts, answers[start:stop])], chunk_images, "right")
        lengths = []
        for i, (prompt, image) in enumerate(zip(prompts, chunk_images)):
            alone = _encode(loaded, [prompt], [image], "right")["input_ids"][0]
            n = len(alone)
            if n >= int(full["attention_mask"][i].sum()) or not torch.equal(full["input_ids"][i, :n], alone):
                raise ValueError("Prompt tokens are not an exact prefix of prompt+answer")
            lengths.append(n)
        logits = loaded.model(**full, use_cache=False).logits
        for i, n in enumerate(lengths):
            end = int(full["attention_mask"][i].sum())
            # Only answer positions: a full-vocabulary float copy of every position can exhaust GPU memory.
            log_probs = torch.log_softmax(logits[i, n - 1:end - 1].float(), dim=-1)
            targets = full["input_ids"][i, n:end]
            value = float(log_probs.gather(1, targets[:, None]).double().sum())
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError("Non-finite answer log-probability")
            scores.append(value)
    return scores


def vision_answer_margins(loaded, images, questions, golds, alternatives, *, batch_size=8):
    """Closed-set margin per item: score(gold) - max score(alternative); see answer_margins.py."""
    if not (len(images) == len(questions) == len(golds) == len(alternatives)):
        raise ValueError("images, questions, golds and alternatives must align")
    flat_images, flat_questions, flat_answers, spans = [], [], [], []
    for image, question, gold, alts in zip(images, questions, golds, alternatives):
        alts = list(alts)
        if not alts or gold in alts or len(set(alts)) != len(alts):
            raise ValueError("Alternatives must be nonempty, unique and exclude the gold answer")
        options = [gold, *alts]
        spans.append((len(flat_answers), len(options)))
        flat_images += [image] * len(options)
        flat_questions += [question] * len(options)
        flat_answers += options
    scores = score_vision_answers(loaded, flat_images, flat_questions, flat_answers, batch_size=batch_size)
    results = []
    for start, count in spans:
        gold_score, alt_scores = scores[start], scores[start + 1:start + count]
        best = max(range(len(alt_scores)), key=alt_scores.__getitem__)
        results.append({"gold_logprob": gold_score, "best_alternative": flat_answers[start + 1 + best],
                        "best_alternative_logprob": alt_scores[best], "margin": gold_score - alt_scores[best]})
    return results


@torch.inference_mode()
def next_token_logprobs(loaded, images, questions, candidates, *, batch_size=8):
    """Log-probability of each single-token candidate answer right after each prompt.

    One forward pass per prompt (left padding, last position only). Equals
    ``score_vision_answers`` for one-token answers; every candidate must be exactly one
    token appended to the prompt (checked on the first prompt), otherwise refused.
    Returns one {candidate: logprob} dict per question, in input order.
    """
    _check(loaded, images, questions, batch_size)
    candidates = list(candidates)
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Candidates must be nonempty and unique")
    prompt = format_vision_prompt(loaded.processor, questions[0])
    alone = _encode(loaded, [prompt], [images[0]], "right")["input_ids"][0]
    ids = []
    for candidate in candidates:
        full = _encode(loaded, [prompt + candidate], [images[0]], "right")["input_ids"][0]
        if len(full) != len(alone) + 1 or not torch.equal(full[:-1], alone):
            raise ValueError(f"Candidate is not a single appended token: {candidate!r}")
        ids.append(int(full[-1]))
    index = torch.tensor(ids, device=loaded.device)
    results = []
    for start in range(0, len(questions), batch_size):
        texts = [format_vision_prompt(loaded.processor, q) for q in questions[start:start + batch_size]]
        batch = _encode(loaded, texts, images[start:start + batch_size], "left")
        # Left padding puts every prompt's last token at -1; keep only that position's logits.
        logits = loaded.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        chosen = torch.log_softmax(logits, dim=-1)[:, index].double().cpu()
        if not torch.isfinite(chosen).all():
            raise ValueError("Non-finite next-token log-probability")
        results.extend({c: float(v) for c, v in zip(candidates, row)} for row in chosen)
    return results
