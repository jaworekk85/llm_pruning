"""Layer-wise readout of candidate next tokens (logit lens) at the answer position.

For each prompt the residual stream after every decoder layer (and the embeddings) at
the last prompt position is passed through the model's own final norm and unembedding,
giving log-probabilities of caller-chosen candidate token ids per layer. The final
layer reproduces the model's next-token distribution exactly. Intermediate layers are
a descriptive lens, not a causal measurement; early layers are often poorly calibrated.
"""
from __future__ import annotations

import torch

from .short_answers import encode_short_prompts

READOUT_TYPES = {"llama", "qwen2", "mistral"}


def final_norm_and_head(model):
    """Explicit adapters only: decoder-only Llama-style models with ``model.norm``."""
    if model.config.model_type not in READOUT_TYPES:
        raise ValueError(f"No layer-readout adapter for model_type={model.config.model_type!r}")
    return model.model.norm, model.get_output_embeddings()


@torch.inference_mode()
def candidate_logprobs_by_layer(loaded, prompts, candidates, *, policy, batch_size=4):
    """Returns a float tensor [prompt, layer 0..L, candidate] of log-probabilities.

    ``candidates`` holds one list of token ids per prompt (equal length across prompts).
    Layer 0 is the embedding output; layer L the last decoder layer (exact next-token).
    """
    if len(prompts) != len(candidates) or not prompts:
        raise ValueError("One candidate list per prompt required")
    width = len(candidates[0])
    if width < 1 or any(len(c) != width for c in candidates):
        raise ValueError("Candidate lists must be nonempty and of equal length")
    vocab = loaded.model.config.vocab_size
    if any(type(t) is not int or not 0 <= t < vocab for c in candidates for t in c):
        raise ValueError("Candidates must be token ids within the vocabulary")
    norm, head = final_norm_and_head(loaded.model)
    out = []
    for start in range(0, len(prompts), batch_size):
        encoded = encode_short_prompts(loaded, prompts[start:start + batch_size], policy)
        mask = encoded["attention_mask"]
        position_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)  # left padding: real tokens start at 0
        hidden = loaded.model(input_ids=encoded["input_ids"].to(loaded.device),
                              attention_mask=mask.to(loaded.device), position_ids=position_ids.to(loaded.device),
                              output_hidden_states=True, use_cache=False).hidden_states
        ids = torch.tensor(candidates[start:start + batch_size], device=loaded.device)
        layers = []
        for index, state in enumerate(hidden):
            last = state[:, -1, :]
            # HF already applies the final norm to the last hidden state.
            logits = head(last if index == len(hidden) - 1 else norm(last)).float()
            layers.append(torch.log_softmax(logits, dim=-1).gather(1, ids))
        out.append(torch.stack(layers, dim=1).cpu())
    return torch.cat(out)
