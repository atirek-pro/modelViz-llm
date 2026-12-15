"""Offline fixtures: every test model is built here (tiny Llama / GPT-2 with a tokenizer
trained on the spot), and all outputs go to a temporary MODELS_ROOT, never to the SSD."""

import json
import os
import tempfile
from pathlib import Path

# Must happen before model_viz is imported: storage reads these at import time.
_ROOT = Path(tempfile.mkdtemp(prefix="model_viz_tests_"))
os.environ["MODELS_ROOT"] = str(_ROOT)
os.environ["REDIS_URL"] = os.environ.get("MODEL_VIZ_TEST_REDIS", "redis://127.0.0.1:1/0")   # unreachable -> memory cache
if os.environ.get("MODEL_VIZ_NETWORK_TESTS") != "1":     # network tests (test_ground_truth.py) need the Hub
    os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pytest  # noqa: E402

CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}<|end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")


def _tokenizer(out: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast
    corpus = ["The capital of France is Paris.", "Arrr, matey! Yo ho ho!", "Tell me about the moon and the sea.",
              "I love this, it is wonderful.", "I hate this, it is awful."] * 50
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=320, special_tokens=["<unk>", "<s>", "</s>", "<pad>",
                                                                                          "<|user|>", "<|assistant|>", "<|system|>", "<|end|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>")
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(out)
    return fast


@pytest.fixture(scope="session")
def models_root():
    return _ROOT


@pytest.fixture(scope="session")
def tiny_llama(tmp_path_factory) -> Path:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    d = tmp_path_factory.mktemp("tiny_llama")
    tok = _tokenizer(d)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                      tie_word_embeddings=False)
    LlamaForCausalLM(cfg).save_pretrained(d, safe_serialization=True)
    return d


@pytest.fixture(scope="session")
def tiny_gpt2_tok(tmp_path_factory) -> Path:
    """Tiny GPT-2 (Conv1D layers) with a tokenizer, for tuning."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    d = tmp_path_factory.mktemp("tiny_gpt2_tok")
    tok = _tokenizer(d)
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_embd=64, n_layer=2, n_head=4, n_positions=128,
                               bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                               pad_token_id=tok.pad_token_id)).save_pretrained(d)
    return d


@pytest.fixture(scope="session")
def tiny_mixtral(tmp_path_factory) -> Path:
    """Tiny MoE (4 experts, top-2). Saved in transformers' fused-expert layout."""
    import torch
    from transformers import MixtralConfig, MixtralForCausalLM
    d = tmp_path_factory.mktemp("tiny_mixtral")
    tok = _tokenizer(d)
    torch.manual_seed(0)
    cfg = MixtralConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2,
                        max_position_embeddings=128, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                        pad_token_id=tok.pad_token_id, tie_word_embeddings=False)
    MixtralForCausalLM(cfg).save_pretrained(d, safe_serialization=True)
    return d


@pytest.fixture(scope="session")
def tiny_llama_variant(tiny_llama, tmp_path_factory) -> Path:
    """tiny_llama with exactly one tensor changed (for compare tests)."""
    import shutil
    from safetensors.torch import load_file, save_file
    d = tmp_path_factory.mktemp("tiny_llama_variant")
    for f in tiny_llama.iterdir():
        shutil.copy2(f, d / f.name)
    sd = load_file(str(d / "model.safetensors"))
    sd["model.layers.1.mlp.down_proj.weight"] = sd["model.layers.1.mlp.down_proj.weight"] * 2
    save_file(sd, str(d / "model.safetensors"), metadata={"format": "pt"})
    return d


@pytest.fixture(scope="session")
def tiny_gpt2(tmp_path_factory) -> Path:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel
    d = tmp_path_factory.mktemp("tiny_gpt2")
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=320, n_embd=64, n_layer=2, n_head=4, n_positions=64)).save_pretrained(d)
    return d


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from model_viz.api.app import app
    return TestClient(app)


def jsonl(rows) -> str:
    return "\n".join(json.dumps(r) for r in rows)
