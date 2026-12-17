"""Back-patching on a tiny random Llama: identity, effect and controls."""
import pytest
import torch

from llm_pruning.layer_patching import generate_backpatched, last_position_layer_outputs, last_position_patch
from llm_pruning.short_answers import generate_short_answers


@pytest.fixture
def deep_loaded(tiny_loaded):
    from transformers import LlamaConfig, LlamaForCausalLM
    from llm_pruning.models import LoadedModel
    torch.manual_seed(5)
    config = LlamaConfig(vocab_size=tiny_loaded.model.config.vocab_size, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=1024, pad_token_id=0, eos_token_id=1)
    return LoadedModel(LlamaForCausalLM(config).eval(), tiny_loaded.tokenizer, torch.device("cpu"))


PROMPTS = ["Q: 12 then?", "Code 7 maps to", "A longer prompt here:"]


def test_recorded_outputs_match_hidden_states(deep_loaded):
    states = last_position_layer_outputs(deep_loaded, PROMPTS[:1], policy="plain_short_v1", batch_size=1)
    assert states.shape == (1, 4, 32)
    from llm_pruning.short_answers import encode_short_prompts
    encoded = encode_short_prompts(deep_loaded, PROMPTS[:1], "plain_short_v1")
    hidden = deep_loaded.model(**encoded, output_hidden_states=True).hidden_states
    assert torch.allclose(states[0, 1], hidden[2][0, -1], atol=1e-5)


def test_patch_with_own_value_is_identity_and_patches_change_outputs(deep_loaded):
    kwargs = {"policy": "plain_short_v1", "batch_size": 2, "max_new_tokens": 4}
    base = generate_short_answers(deep_loaded, PROMPTS, **kwargs)
    states = last_position_layer_outputs(deep_loaded, PROMPTS, policy="plain_short_v1", batch_size=2)
    with last_position_patch(deep_loaded.model, 1, states[:2, 1]):
        same = generate_short_answers(deep_loaded, PROMPTS[:2], **kwargs)
    assert same == base[:2]
    patched = generate_backpatched(deep_loaded, PROMPTS, states, target=0, source=3, **kwargs)
    shuffled = generate_backpatched(deep_loaded, PROMPTS, states, target=0, source=3, source_order=[1, 2, 0], **kwargs)
    assert len(patched) == len(shuffled) == 3
    with last_position_patch(deep_loaded.model, 0, states[:, 3]):
        repatched = last_position_layer_outputs(deep_loaded, PROMPTS, policy="plain_short_v1", batch_size=3)
    assert torch.allclose(repatched[:, 0], states[:, 3], atol=1e-6)
    assert not torch.allclose(repatched[:, 1], states[:, 1], atol=1e-3)
    with pytest.raises(ValueError):
        generate_backpatched(deep_loaded, PROMPTS, states, target=2, source=2, **kwargs)
    with pytest.raises(ValueError):
        generate_backpatched(deep_loaded, PROMPTS, states, target=0, source=1, source_order=[0, 0, 1], **kwargs)


def test_backpatch_script_runs_on_tiny_model_and_restores(tmp_path, deep_loaded):
    import csv
    import json
    from dataclasses import replace
    from unittest.mock import patch
    from experiments.icml2027.run_composition_backpatch import run
    from tests.test_controlled_composition import config_for
    config = replace(config_for(tmp_path), revision="0" * 40)
    original = {n: p.clone() for n, p in deep_loaded.model.named_parameters()}
    with patch("experiments.icml2027.run_composition_backpatch.load_model", return_value=deep_loaded):
        output = run(config, "bp", mode="composed", seed=7, retained=.5, gaps=[1, 2], stride=1, control_gap=1,
                     batch_size=4, results_root=tmp_path / "r")
    with (output / "backpatch.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    own = [r for r in rows if r["patch"] == "own"]
    assert len(own) == 2 * (3 + 2) and len([r for r in rows if r["patch"] == "other_episode"]) == 2 * 3
    assert {r["model_state"] for r in rows} == {"dense", "pruned"}
    assert json.loads((output / "manifest.json").read_text())["status"] == "complete"
    assert all(torch.equal(p, original[n]) for n, p in deep_loaded.model.named_parameters())
    with (output / "episodes.csv").open(newline="") as handle:
        episodes = list(csv.DictReader(handle))
    assert len(episodes) == len(rows) * len({e["record_id"] for e in episodes})
    with patch("experiments.icml2027.run_composition_backpatch.load_model", return_value=deep_loaded):
        frozen = run(config, "bp_frozen", mode="composed", seed=7, retained=.5, gaps=[1], stride=1, control_gap=1,
                     batch_size=4, results_root=tmp_path / "r", fixed_pairs=[(0, 3)])
    with (frozen / "backpatch.csv").open(newline="") as handle:
        frozen_rows = list(csv.DictReader(handle))
    assert [(r["patch"], r["target"], r["source"]) for r in frozen_rows if r["model_state"] == "pruned"] == [
        ("none", "", ""), ("own", "0", "3"), ("other_episode", "0", "3"), ("mean_state", "0", "3"),
        ("other_episode_same_layer", "0", "3"), ("same_episode_b_prompt", "0", "3"),
        ("mean_state_same_layer", "0", "3"), ("random_norm_matched", "0", "3"), ("mean_state_shuffled_dims", "0", "3")]
    from experiments.icml2027.run_composition_backpatch import random_like_means, shuffled_like_means
    import numpy as np
    means = {"composed": torch.arange(8.), "b": torch.ones(8)}
    variant = np.array(["composed", "b", "composed"])
    rand = random_like_means(means, variant, 3)
    assert torch.allclose(rand.norm(dim=1), torch.stack([means[v].norm() for v in variant]))
    assert torch.equal(rand, random_like_means(means, variant, 3))
    shuf = shuffled_like_means(means, variant, 3)
    assert torch.equal(shuf[0].sort().values, means["composed"]) and torch.equal(shuf[0], shuf[2])
    with patch("experiments.icml2027.run_composition_backpatch.load_model", return_value=deep_loaded):
        foreign = run(config, "bp_foreign", mode="composed", seed=7, retained=.5, gaps=[1], stride=1, control_gap=1,
                      batch_size=4, results_root=tmp_path / "r", fixed_pairs=[(1, 2)], foreign_config=config,
                      vector_config=replace(config, split="discovery"),
                      foreign_vector_config=replace(config, split="discovery"))
    with (foreign / "backpatch.csv").open(newline="") as handle:
        patches = {r["patch"] for r in csv.DictReader(handle)}
    assert {"foreign_task_mean", "heldout_mean_state", "heldout_foreign_task_mean"} <= patches
    with pytest.raises(ValueError), patch("experiments.icml2027.run_composition_backpatch.load_model",
                                          return_value=deep_loaded):
        run(config, "bp_leak", mode="composed", seed=7, retained=.5, gaps=[1], stride=1, control_gap=1,
            batch_size=4, results_root=tmp_path / "r", fixed_pairs=[(1, 2)], vector_config=replace(config, split="test"))
    with pytest.raises(ValueError):
        run(replace(config, split="test"), "bp2", mode="composed", seed=7, retained=.5, gaps=[1], stride=1,
            control_gap=1, batch_size=4, results_root=tmp_path / "r")


def test_backpatch_script_on_quantized_model(tmp_path, deep_loaded):
    import csv
    from dataclasses import replace
    from unittest.mock import patch
    from experiments.icml2027.run_composition_backpatch import run
    from tests.test_controlled_composition import config_for
    config = replace(config_for(tmp_path), revision="0" * 40, quantizer="rtn", bits=(3,), retained_fractions=(1.0,),
                     quant_group_size=16)
    original = {n: p.clone() for n, p in deep_loaded.model.named_parameters()}
    with patch("experiments.icml2027.run_composition_backpatch.load_model", return_value=deep_loaded):
        output = run(config, "bpq", mode="composed", seed=7, retained=1.0, gaps=[1], stride=1, control_gap=1,
                     batch_size=4, results_root=tmp_path / "r", fixed_pairs=[(0, 2)])
    with (output / "backpatch.csv").open(newline="") as handle:
        assert {r["model_state"] for r in csv.DictReader(handle)} == {"dense", "pruned"}
    assert "rtn 3-bit" in (output / "summary.md").read_text()
    assert all(torch.equal(p, original[n]) for n, p in deep_loaded.model.named_parameters())


def test_backpatch_test_split_requires_matching_frozen_protocol(tmp_path, deep_loaded):
    import csv
    import json
    from dataclasses import replace
    from unittest.mock import patch
    from experiments.icml2027.run_composition_backpatch import backpatch_protocol, run
    from tests.test_controlled_composition import config_for
    val = replace(config_for(tmp_path), revision="0" * 40, split="validation")
    screen_file = tmp_path / "screen_protocol.json"
    screen_file.write_text(json.dumps(val.protocol()))
    test_cfg = replace(val, split="test", test_protocol_path=screen_file)
    disc = replace(val, split="discovery")
    kwargs = {"mode": "composed", "retained": .5, "batch_size": 4}
    frozen = tmp_path / "backpatch_protocol.json"
    frozen.write_text(json.dumps(backpatch_protocol(val, seeds=[7], pairs=[(0, 3)], vector_config=disc,
                                                    foreign_vector_config=None, **kwargs)))
    common = {"gaps": [1], "stride": 1, "control_gap": 1, "results_root": tmp_path / "r", "vector_config": disc,
              "backpatch_protocol_path": frozen, **kwargs}
    with patch("experiments.icml2027.run_composition_backpatch.load_model", return_value=deep_loaded):
        output = run(test_cfg, "bp_test", seed=7, fixed_pairs=[(0, 3)], **common)
        for name, seed, pairs in (("bad_seed", 8, [(0, 3)]), ("bad_pair", 7, [(1, 3)])):
            with pytest.raises(ValueError):
                run(test_cfg, name, seed=seed, fixed_pairs=pairs, **common)
        with pytest.raises(ValueError):
            run(test_cfg, "no_protocol", seed=7, fixed_pairs=[(0, 3)], **{**common, "backpatch_protocol_path": None})
    with (output / "episodes.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["source_group_id"] for r in rows} and "heldout_mean_state" in {r["patch"] for r in rows}
    with pytest.raises(ValueError):
        backpatch_protocol(val, seeds=[7], pairs=[(0, 3)], vector_config=replace(val, split="test"),
                           foreign_vector_config=None, **kwargs)
