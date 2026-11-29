"""Offline tokenizer audit: exact lengths, context fit, boundary merges, artifacts."""
import json
from unittest.mock import patch

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from experiments.icml2027.audit_composition_tokens import run_audit
from llm_pruning.prompt_records import PromptRecord
from llm_pruning.short_answers import format_short_prompt
from llm_pruning.token_audit import audit_short_prompts, length_stats
from test_composition_data import dataset_config


def record(rid, prompt, target, variant="a", split="discovery"):
    return PromptRecord(rid, "d", prompt, split, "synthetic", "s", "short_answer", "easy", "en",
                        target=target, metadata={"variant": variant})


def merging_tokenizer(merges):
    vocabulary = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocabulary.update({c: i + 3 for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    for left, right in merges:
        vocabulary[left + right] = len(vocabulary)
    impl = Tokenizer(models.BPE(vocab=vocabulary, merges=list(merges), unk_token="<unk>"))
    impl.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    impl.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=impl, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def test_lengths_match_exact_formatting_and_groups(tiny_loaded):
    tokenizer = tiny_loaded.tokenizer
    records = [record("r1", "Q one?", "12"), record("r2", "Question two?", "7", variant="b")]
    audit = audit_short_prompts(tokenizer, records, "plain_short_v1", context_limit=1024, reserve_tokens=2)
    expected = [len(tokenizer(format_short_prompt(r.prompt, tokenizer, "plain_short_v1"))["input_ids"])
                for r in records]
    assert [row["prompt_tokens"] for row in audit["rows"]] == expected
    assert set(audit["groups"]) == {"split=discovery|variant=a", "split=discovery|variant=b"}
    assert audit["fits_context"] is True and audit["boundary_failures"] == []
    assert [row["answer_tokens"] for row in audit["rows"]] == [3, 2]  # space + one byte per digit
    assert audit["answers_with_multi_character_tokens"] == []
    tight = audit_short_prompts(tokenizer, records, "plain_short_v1", context_limit=max(expected) + 1, reserve_tokens=2)
    assert tight["fits_context"] is False


def test_boundary_merge_and_multi_digit_tokens_are_reported():
    tokenizer = merging_tokenizer([(":", "Ġ"), ("6", "7")])
    records = [record("r1", "Q?", "67")]
    audit = audit_short_prompts(tokenizer, records, "plain_short_v1")
    assert audit["boundary_failures"] == ["r1"] and audit["answer_tokens"] is None
    joined = audit_short_prompts(tokenizer, records, "plain_short_v1", answer_prefix="")
    assert joined["boundary_failures"] == [] and joined["answers_with_multi_character_tokens"] == ["67"]


def test_length_stats_and_empty_inputs(tiny_loaded):
    assert length_stats([3, 1, 2]) == {"count": 3, "min": 1, "median": 2, "p95": 3, "max": 3, "total": 6}
    with pytest.raises(ValueError):
        length_stats([])
    with pytest.raises(ValueError):
        audit_short_prompts(tiny_loaded.tokenizer, [], "plain_short_v1")


def test_audit_script_writes_artifacts_without_loading_weights(tmp_path, tiny_loaded):
    config = dataset_config(tmp_path)
    module = "experiments.icml2027.audit_composition_tokens"
    with patch(f"{module}.AutoTokenizer.from_pretrained", return_value=tiny_loaded.tokenizer), \
            patch(f"{module}.AutoConfig.from_pretrained", return_value=tiny_loaded.model.config):
        output = run_audit(config, "audit", tmp_path / "results")
        with pytest.raises(FileExistsError):
            run_audit(config, "audit", tmp_path / "results")
    manifest = json.loads((output / "manifest.json").read_text())
    audit = json.loads((output / "audit.json").read_text())
    assert manifest["status"] == "complete" and manifest["model"]["weights_loaded"] is False
    assert manifest["model"]["architecture"]["max_position_embeddings"] == 1024
    assert audit["record_count"] == 6 * 5  # 2 episodes x 3 splits x (4 static + staged)
    assert audit["fits_context"] is True and audit["boundary_failures"] == []
    assert set(audit["calibration_pools"]) == {"composed", "mixed"}
    assert audit["calibration_pools"]["mixed"]["tokens"] > audit["calibration_pools"]["composed"]["tokens"]
    assert len((output / "summary.md").read_text().splitlines()) <= 40
    assert len((output / "token_lengths.csv").read_text().splitlines()) == 1 + 30
