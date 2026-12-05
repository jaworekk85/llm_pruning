"""Logit-lens readout and temporary per-layer restoration inside a Wanda context."""
import pytest
import torch

from llm_pruning.layer_readout import candidate_logprobs_by_layer
from llm_pruning.short_answers import encode_short_prompts
from llm_pruning.wanda import WandaPruning
from tests.test_wanda import calibration


def test_last_layer_readout_equals_next_token_distribution(tiny_loaded):
    prompts = ["Code 12 has value 34.", "What is 7 plus 48?", "x"]
    candidates = [[5, 9], [10, 11], [40, 41]]
    readout = candidate_logprobs_by_layer(tiny_loaded, prompts, candidates, policy="plain_short_v1", batch_size=2)
    layers = tiny_loaded.model.config.num_hidden_layers
    assert readout.shape == (3, layers + 1, 2)
    for i, prompt in enumerate(prompts):  # unpadded single-prompt reference
        encoded = encode_short_prompts(tiny_loaded, [prompt], "plain_short_v1")
        with torch.no_grad():
            logits = tiny_loaded.model(**encoded).logits[0, -1].float()
        expected = torch.log_softmax(logits, -1)[candidates[i]]
        assert torch.allclose(readout[i, -1], expected, atol=1e-5)
    with pytest.raises(ValueError):
        candidate_logprobs_by_layer(tiny_loaded, prompts, [[1], [1, 2], [3]], policy="plain_short_v1")
    with pytest.raises(ValueError):
        candidate_logprobs_by_layer(tiny_loaded, prompts[:1], [[10 ** 6]], policy="plain_short_v1")


def test_dense_layers_restores_selected_layers_then_repruned(tiny_model):
    original = {n: p.detach().clone() for n, p in tiny_model.named_parameters()}
    with WandaPruning(tiny_model) as pruning:
        with pytest.raises(RuntimeError):
            with pruning.dense_layers([0]):
                pass
        pruning.apply(calibration(tiny_model), .5)
        pruned = {n: p.detach().clone() for n, p in tiny_model.named_parameters()}
        layer0 = {id(m) for m in pruning.groups[0].values()}
        names0 = {n for n, m in tiny_model.named_modules() if id(m) in layer0}
        with pruning.dense_layers([0]):
            for n, p in tiny_model.named_parameters():
                module = n.rsplit(".", 1)[0]
                expected = original[n] if module in names0 and n.endswith("weight") else pruned[n]
                assert torch.equal(p, expected), n
        assert all(torch.equal(p, pruned[n]) for n, p in tiny_model.named_parameters())
        with pytest.raises(ValueError):
            with pruning.dense_layers([len(pruning.groups)]):
                pass
    assert all(torch.equal(p, original[n]) for n, p in tiny_model.named_parameters())


def test_localization_script_runs_on_tiny_model_and_restores(tmp_path, tiny_loaded):
    import json
    from dataclasses import replace
    from unittest.mock import patch
    from experiments.icml2027.run_composition_localization import run
    from tests.test_controlled_composition import config_for
    config = replace(config_for(tmp_path), revision="0" * 40)
    original = {n: p.clone() for n, p in tiny_loaded.model.named_parameters()}
    with patch("experiments.icml2027.run_composition_localization.load_model", return_value=tiny_loaded):
        output = run(config, "loc", mode="composed", seed=7, retained=.5, window=1, results_root=tmp_path / "r")
    result = json.loads((output / "localization.json").read_text())
    layers = tiny_loaded.model.config.num_hidden_layers
    assert [item["layers"] for item in result["restoration_sweep"]] == [[i] for i in range(layers)]
    lens = result["dense"]["lens"]["composed"]
    assert len(lens["final_minus_intermediate"]) == layers + 1
    assert set(result["pruned"]["accuracy"]) == {"a", "b", "composed", "oracle", "staged"}
    assert json.loads((output / "manifest.json").read_text())["status"] == "complete"
    assert all(torch.equal(p, original[n]) for n, p in tiny_loaded.model.named_parameters())
    with pytest.raises(ValueError):
        run(replace(config, split="test"), "loc2", mode="composed", seed=7, retained=.5, window=1,
            results_root=tmp_path / "r")
