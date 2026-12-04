"""Shared offline tiny models and local tokenizer; no pretrained downloads."""
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from llm_pruning.models import LoadedModel


@pytest.fixture(params=["llama", "qwen2"])
def tiny_model(request):
    config_cls, model_cls = {
        "llama": (LlamaConfig, LlamaForCausalLM),
        "qwen2": (Qwen2Config, Qwen2ForCausalLM),
    }[request.param]
    torch.manual_seed(31)
    config = config_cls(
        vocab_size=32, hidden_size=16, intermediate_size=18,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=32, attention_dropout=0.0,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, use_cache=False,
    )
    config._attn_implementation = "eager"
    return model_cls(config).eval()


@pytest.fixture
def tiny_loaded():
    # Byte-level BPE with no merges gives stable prompt boundaries without a download.
    vocabulary = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocabulary.update({char: index + 3 for index, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    tokenizer_impl = Tokenizer(models.BPE(vocab=vocabulary, merges=[], unk_token="<unk>"))
    tokenizer_impl.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer_impl.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer_impl, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    torch.manual_seed(19)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=1024, pad_token_id=0, eos_token_id=1,
    )).eval()
    return LoadedModel(model, tokenizer, torch.device("cpu"))


@pytest.fixture
def tiny_vlm():
    """Random two-layer Qwen2-VL with a byte-level tokenizer and tiny images; no downloads."""
    from transformers import (Qwen2VLConfig, Qwen2VLForConditionalGeneration, Qwen2VLImageProcessor,
                              Qwen2VLProcessor, Qwen2VLVideoProcessor)
    from llm_pruning.vision_language import LoadedVisionModel

    special = ["<pad>", "<eos>", "<unk>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    vocabulary = {token: index for index, token in enumerate(special)}
    vocabulary.update({char: index + len(special) for index, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    impl = Tokenizer(models.BPE(vocab=vocabulary, merges=[], unk_token="<unk>"))
    impl.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    impl.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=impl, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
                                        additional_special_tokens=special[3:])
    tokenizer.image_token, tokenizer.video_token = "<|image_pad|>", "<|video_pad|>"
    template = ("{% for m in messages %}{{ m['role'] }}: {% for c in m['content'] %}{% if c['type'] == 'image' %}"
                "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c['text'] }}{% endif %}{% endfor %}\n"
                "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}")
    processor = Qwen2VLProcessor(image_processor=Qwen2VLImageProcessor(min_pixels=56 * 56, max_pixels=56 * 56),
                                 tokenizer=tokenizer, video_processor=Qwen2VLVideoProcessor(), chat_template=template)
    config = Qwen2VLConfig(
        text_config=dict(vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                         rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]}),
        vision_config=dict(depth=1, embed_dim=16, hidden_size=32, num_heads=2, mlp_ratio=2, patch_size=14,
                           spatial_merge_size=2, temporal_patch_size=2, in_channels=3),
        image_token_id=vocabulary["<|image_pad|>"], video_token_id=vocabulary["<|video_pad|>"],
        vision_start_token_id=vocabulary["<|vision_start|>"])
    torch.manual_seed(23)
    return LoadedVisionModel(Qwen2VLForConditionalGeneration(config).eval(), processor, torch.device("cpu"))
