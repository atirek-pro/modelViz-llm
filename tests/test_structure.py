"""Structure-based detection of blocks / MLP neurons / final norm (no layer-name lists)."""
import pytest
import torch
import transformers

from model_viz.architecture.hf_arch import family_prefix, kind_from_class
from model_viz.architecture.structure import final_norm, find_blocks, hidden_size, mlp_out

TINY = dict(vocab_size=128, hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64)
CASES = [
    # config, expected blocks, neuron module inside a block, final norm
    (transformers.LlamaConfig(**TINY, num_key_value_heads=2), "model.layers", "mlp.down_proj", "model.norm"),
    (transformers.GPT2Config(vocab_size=128, n_embd=32, n_layer=3, n_head=4), "transformer.h", "mlp.c_proj", "transformer.ln_f"),
    (transformers.OPTConfig(vocab_size=128, hidden_size=32, num_hidden_layers=3, num_attention_heads=4, ffn_dim=64,
                            word_embed_proj_dim=32), "model.decoder.layers", "fc2", "model.decoder.final_layer_norm"),
    (transformers.GPTNeoXConfig(**TINY), "gpt_neox.layers", "mlp.dense_4h_to_h", "gpt_neox.final_layer_norm"),
]


@pytest.mark.parametrize("cfg,blocks,neurons,norm", CASES, ids=lambda c: getattr(c, "model_type", None) or str(c))
def test_structure_detection(cfg, blocks, neurons, norm):
    with torch.device("meta"):
        m = transformers.AutoModelForCausalLM.from_config(cfg)
    bp, bl = find_blocks(m)
    assert bp == blocks and len(bl) == 3
    own = {type(x).__name__ for x in m.modules() if type(x).__module__.startswith(type(m).__module__.rsplit(".", 1)[0])}
    pre = family_prefix(own)
    hit = mlp_out(bl[0], hidden_size(m), lambda c: kind_from_class(c, pre) == "attention")
    assert hit and hit[0] == neurons
    fn = final_norm(m, bp)
    assert fn is m.get_submodule(norm)


def test_blocks_ignore_longer_nested_lists():
    """An MoE-style list of experts inside each block must not be taken for the block stack."""
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(16))

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = transformers.PretrainedConfig(num_hidden_layers=2)
            self.embed = torch.nn.Embedding(10, 4)
            self.layers = torch.nn.ModuleList(Block() for _ in range(2))

        def get_input_embeddings(self):
            return self.embed

    bp, bl = find_blocks(Toy())
    assert bp == "layers" and len(bl) == 2


def _arch(cfg):
    from model_viz.architecture.hf_arch import ArchInfo
    d = cfg.to_dict()
    d["architectures"] = [cfg.architectures[0]] if cfg.architectures else None
    return ArchInfo(d)


def test_kinds_from_computation_not_names():
    """Same layer name, different job: decided by what runs (softmax vs nonlinearity), not by the name."""
    g = _arch(transformers.GPT2Config(vocab_size=128, n_embd=32, n_layer=2, n_head=4, architectures=["GPT2LMHeadModel"]))
    k = g.op_info()["kinds"]
    assert k["transformer.h.0.attn.c_proj"][0] == "attention"
    assert k["transformer.h.0.mlp.c_proj"][0] == "mlp"
    assert k["transformer.h.0.ln_1"][0] == "norm" and k["transformer.wte"][0] == "embedding"
    assert k["lm_head"][0] == "head"
    b = _arch(transformers.BertConfig(vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                      intermediate_size=64, architectures=["BertForMaskedLM"]))
    k = b.op_info()["kinds"]
    assert k["bert.encoder.layer.0.attention.output.dense"][0] == "attention"     # projects the attention result
    assert k["bert.encoder.layer.0.output.dense"][0] == "mlp"                     # second half of the FFN
    assert k["cls.predictions.transform.dense"][0] == "head"


def test_children_in_execution_order():
    g = _arch(transformers.LlamaConfig(**TINY, num_key_value_heads=2, architectures=["LlamaForCausalLM"]))
    order = g.op_info()["order"]
    names = sorted(["input_layernorm", "self_attn", "post_attention_layernorm", "mlp"],
                   key=lambda n: order[f"model.layers.0.{n}"])
    assert names == ["input_layernorm", "self_attn", "post_attention_layernorm", "mlp"]
