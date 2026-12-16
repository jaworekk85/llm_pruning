"""Back-patching: write a later layer's residual stream back into an earlier layer.

For each prompt, the decoder-layer outputs at the last prompt position are recorded in a
clean pass. In a second pass the output of layer ``target`` at that position is replaced
by the recorded output of layer ``source`` (``source > target``), so the remaining layers
process the later representation again: a test of whether a computation runs out of
depth (cf. Biran et al., 2024, "Hopping too late"). Only the prompt pass (sequence
length > 1) is patched; generated tokens are not. Explicit adapters: Llama-style
decoder stacks at ``model.model.layers``. Descriptive intervention, not a circuit claim.
"""
from __future__ import annotations

import contextlib

import torch

from .short_answers import encode_short_prompts, generate_short_answers

PATCH_TYPES = {"llama", "qwen2", "mistral"}


def decoder_layers(model):
    if model.config.model_type not in PATCH_TYPES:
        raise ValueError(f"No back-patching adapter for model_type={model.config.model_type!r}")
    return model.model.layers


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


@torch.inference_mode()
def last_position_layer_outputs(loaded, prompts, *, policy, batch_size=8):
    """Tensor [prompt, layer, hidden]: raw decoder-layer outputs at the last prompt position (CPU)."""
    layers = decoder_layers(loaded.model)
    captured, out = {}, []

    def make_hook(index):
        def hook(module, inputs, output):
            captured[index] = _hidden(output)[:, -1].detach()
        return hook

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    try:
        for start in range(0, len(prompts), batch_size):
            encoded = encode_short_prompts(loaded, prompts[start:start + batch_size], policy)
            mask = encoded["attention_mask"]
            position_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
            captured.clear()
            loaded.model(input_ids=encoded["input_ids"].to(loaded.device), attention_mask=mask.to(loaded.device),
                         position_ids=position_ids.to(loaded.device), use_cache=False)
            out.append(torch.stack([captured[i] for i in range(len(layers))], dim=1).cpu())
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(out)


@contextlib.contextmanager
def last_position_patch(model, layer, vectors):
    """Replace layer ``layer``'s output at the last position by ``vectors`` [batch, hidden] in prompt passes."""
    layers = decoder_layers(model)
    if not 0 <= layer < len(layers):
        raise ValueError("layer out of range")

    def hook(module, inputs, output):
        hidden = _hidden(output)
        if hidden.shape[1] == 1:
            return None
        if hidden.shape[0] != vectors.shape[0]:
            raise ValueError("Patch vectors do not match the batch")
        hidden = hidden.clone()
        hidden[:, -1] = vectors.to(device=hidden.device, dtype=hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    handle = layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def generate_backpatched(loaded, prompts, layer_outputs, *, target, source, policy, batch_size=8,
                         max_new_tokens=16, source_order=None):
    """Greedy answers with layer ``target``'s last-position output set to layer ``source``'s recorded output.

    ``layer_outputs`` comes from :func:`last_position_layer_outputs` on the same prompts.
    ``source_order`` (a permutation of prompt indices) takes each prompt's patch from another
    prompt instead: a control for injecting any later-layer state.
    """
    if not 0 <= target < source < layer_outputs.shape[1]:
        raise ValueError("Require 0 <= target < source < number of layers")
    if layer_outputs.shape[0] != len(prompts):
        raise ValueError("One recorded state per prompt required")
    order = list(range(len(prompts))) if source_order is None else list(source_order)
    if sorted(order) != list(range(len(prompts))):
        raise ValueError("source_order must be a permutation of prompt indices")
    return generate_patched(loaded, prompts, target, layer_outputs[order, source], policy=policy,
                            batch_size=batch_size, max_new_tokens=max_new_tokens)


def generate_patched(loaded, prompts, layer, vectors, *, policy, batch_size=8, max_new_tokens=16):
    """Greedy answers with layer ``layer``'s last-position output set to ``vectors`` [prompt, hidden]
    (one row per prompt; a single row [hidden] is broadcast to every prompt)."""
    vectors = torch.as_tensor(vectors)
    if vectors.dim() == 1:
        vectors = vectors.expand(len(prompts), -1)
    if vectors.dim() != 2 or vectors.shape[0] != len(prompts):
        raise ValueError("One patch vector per prompt (or a single shared vector) required")

    def context(start, stop):
        return last_position_patch(loaded.model, layer, vectors[start:stop])

    return generate_short_answers(loaded, prompts, policy=policy, batch_size=batch_size,
                                  max_new_tokens=max_new_tokens, batch_context=context)
