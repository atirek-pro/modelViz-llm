"""Loading every supported format, and the layer tree / classification."""

import numpy as np
import pytest

from model_viz.formats.loaders import open_source
from model_viz.architecture.tree import build_tree, display_paths


def _tensor_kinds(tree):
    out = {}

    def walk(n):
        if "tensor" in n:
            out[n["tensor"]["key"]] = n["kind"]
        for c in n.get("children", []):
            walk(c)
    walk(tree)
    return out


def test_local_safetensors_reads_real_structure(tiny_llama):
    src = open_source(str(tiny_llama))
    assert src.kind == "local-safetensors" and src.config["model_type"] == "llama"
    assert src.tensors["model.layers.0.self_attn.k_proj.weight"].shape == (32, 64)   # 2 kv heads x 16
    assert len([n for n in src.tensors if ".layers." in n]) == 3 * 9
    assert src.fingerprint.startswith("local-safetensors:")


def test_tensor_values_match_torch(tiny_llama):
    from safetensors.torch import load_file
    src = open_source(str(tiny_llama))
    arr, sampled = src.load("model.layers.2.mlp.up_proj.weight", 1 << 30)
    ref = load_file(str(tiny_llama / "model.safetensors"))["model.layers.2.mlp.up_proj.weight"].float().numpy()
    assert not sampled and np.allclose(arr, ref)


def test_large_tensor_is_sampled_by_rows(tiny_llama):
    src = open_source(str(tiny_llama))
    arr, sampled = src.load("model.embed_tokens.weight", 64 * 4 * 10)       # 10 rows of 64 floats
    assert sampled and arr.shape == (10, 64)


def test_torch_checkpoint(tmp_path):
    import torch
    m = torch.nn.Sequential(torch.nn.Embedding(50, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 50))
    torch.save(m.state_dict(), tmp_path / "m.pt")
    src = open_source(str(tmp_path / "m.pt"))
    assert src.kind == "local-torch" and set(src.tensors) >= {"0.weight", "1.weight", "2.weight"}


def test_classification_by_class_name_and_order(tiny_llama):
    from model_viz.core.registry import Loaded
    it = Loaded(open_source(str(tiny_llama)))
    kinds = _tensor_kinds(it.tree)
    assert kinds["model.layers.0.self_attn.q_proj.weight"] == "attention"
    assert kinds["model.layers.0.mlp.gate_proj.weight"] == "mlp"
    assert kinds["model.layers.0.input_layernorm.weight"] == "norm"
    assert kinds["model.embed_tokens.weight"] == "embedding"
    model = it.tree["children"][0]
    block = next(c for c in model["children"] if c["name"] == "layers")["children"][0]
    assert [c["name"] for c in block["children"]] == ["input_layernorm", "self_attn", "post_attention_layernorm", "mlp"]


def test_gpt2_norms_are_not_split_into_layers(tiny_gpt2):
    src = open_source(str(tiny_gpt2))
    paths = display_paths(src.tensors)
    key = next(k for k in paths if k.endswith("h.0.ln_1.weight"))      # "transformer." prefix when saved locally
    assert paths[key] == key


def test_jax_style_layer_names_are_grouped():
    from model_viz.formats.loaders import TensorMeta
    t = {f"transformer.layer_{i}.attn.q_einsum.w": TensorMeta("x", "F32", (4, 8, 2), "f") for i in range(3)}
    t.update({f"transformer.layer_{i}.mlp.linear": TensorMeta("x", "F32", (16, 8), "f") for i in range(3)})
    t.update({f"transformer.layer_{i}.pre_attention_norm.scale": TensorMeta("x", "F32", (8,), "f") for i in range(3)})
    tree = build_tree(t)
    layer = tree["children"][0]["children"][0]
    assert layer["name"] == "layer" and layer["repeated"] and len(layer["children"]) == 3


def test_unknown_class_is_not_shape_guessed():
    """A Mamba-style mixer must not be labelled attention / MLP from its shapes."""
    from model_viz.architecture.tree import _kind_by_class

    class FakeArch:
        ok = True

        def class_of(self, p):
            return {"backbone.layers.0.mixer": "WeirdMixerV9", "backbone.layers.0": "WeirdBlock"}.get(p)
    kind, cls, nearest = _kind_by_class(["backbone", "layers", "0", "mixer", "x_proj", "weight"], FakeArch())
    assert kind == "ssm" and cls == "WeirdMixerV9"       # 'Mixer' rule
    kind, _, nearest = _kind_by_class(["backbone", "layers", "0", "foo", "weight"], type("A", (), {"ok": True, "class_of": lambda s, p: "Strange" if p.endswith("foo") else None})())
    assert kind is None and nearest == "Strange"


@pytest.mark.slow
def test_pt2_and_onnx_graphs(tmp_path, tiny_llama):
    import torch
    from transformers import AutoModelForCausalLM
    from model_viz.core.registry import Loaded
    m = AutoModelForCausalLM.from_pretrained(tiny_llama, attn_implementation="eager").eval()
    m.config.use_cache = False
    torch.export.save(torch.export.export(m, (), {"input_ids": torch.zeros(1, 6, dtype=torch.long)}, strict=False), tmp_path / "m.pt2")
    it = Loaded(open_source(str(tmp_path / "m.pt2")))
    g = it.arch.graph()
    assert "error" not in g and any(n.get("residual") for n in g["nodes"])

    class Block(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.ln, s.fc = torch.nn.LayerNorm(16), torch.nn.Linear(16, 16)

        def forward(s, x):
            return x + s.fc(s.ln(x))

    class Mini(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.emb = torch.nn.Embedding(50, 16)
            s.blocks = torch.nn.ModuleList(Block() for _ in range(2))
            s.head = torch.nn.Linear(16, 50)

        def forward(s, ids):
            x = s.emb(ids)
            for b in s.blocks:
                x = b(x)
            return s.head(x)
    torch.onnx.export(Mini().eval(), (torch.zeros(1, 5, dtype=torch.long),), tmp_path / "m.onnx", dynamo=False)
    it = Loaded(open_source(str(tmp_path / "m.onnx")))
    g = it.arch.graph()
    assert "error" not in g and len([b for b in g["blocks"]]) == 2


def test_family_prefix_does_not_decide_kind():
    """A model family whose name contains a rule word (EmbeddingGemma…) must not make every layer an embedding."""
    from model_viz.architecture.hf_arch import family_prefix, kind_from_class
    own = ["EmbeddingGemma2Attention", "EmbeddingGemma2MLP", "EmbeddingGemma2RMSNorm", "EmbeddingGemma2Model"]
    p = family_prefix(own)
    assert p == "EmbeddingGemma2"
    assert kind_from_class("EmbeddingGemma2Attention", p) == "attention"
    assert kind_from_class("EmbeddingGemma2MLP", p) == "mlp"
    assert kind_from_class("EmbeddingGemma2RMSNorm", p) == "norm"
    assert kind_from_class("Gemma4TextScaledWordEmbedding", family_prefix(["Gemma4TextModel", "Gemma4VisionModel"])) == "embedding"


def test_graph_shapes_are_plain_ints():
    from model_viz.architecture.hf_arch import _dims
    import json
    assert json.dumps(_dims((1, 8, 64))) == "[1, 8, 64]"


def test_quantised_checkpoint_counts_and_mxfp4_decode():
    import numpy as np

    from model_viz.architecture.hf_arch import has_model_code
    from model_viz.architecture.tree import logical_numel, quant_scheme
    from model_viz.formats.loaders import TensorMeta
    from model_viz.formats.stats import mxfp4_dequant
    ct = {"quantization_config": {"format": "mxfp4-pack-quantized", "config_groups": {"g": {"weights": {"num_bits": 4}}}}}
    s = quant_scheme(ct)
    assert s["bits"] == 4 and s["method"] == "compressed-tensors"
    packed = TensorMeta("a.weight_packed", "U8", (8, 16), "f", 0, 128)
    scale = TensorMeta("a.weight_scale", "U8", (8, 1), "f", 0, 8)
    assert logical_numel("a.weight_packed", packed, s) == 8 * 32          # two 4-bit weights per byte
    assert logical_numel("a.weight_scale", scale, s) == 0                 # scales are not parameters
    gptq = quant_scheme({"quantization_config": {"quant_method": "gptq", "bits": 4}})
    assert logical_numel("x.qweight", TensorMeta("x.qweight", "I32", (4, 8), "f", 0, 128), gptq) == 4 * 8 * 8
    assert logical_numel("w", TensorMeta("w", "BF16", (3, 3), "f", 0, 18), None) == 9
    # MXFP4: byte 0x21 = low nibble 1 (0.5), high nibble 2 (1.0); scale 128 = 2^1
    p = np.full((1, 16), 0x21, np.uint8)
    out = mxfp4_dequant(p, np.array([[128]], np.uint8), 1)
    assert out.shape == (1, 32) and out[0, 0] == 1.0 and out[0, 1] == 2.0
    assert out[0, 3] == 2.0 and abs(float(out.mean()) - 1.5) < 1e-6
    # repos that only ship config / tokenizer code can't be traced even with their code enabled
    assert has_model_code({"auto_map": {"AutoModelForCausalLM": "m.X", "AutoConfig": "c.Y"}})
    assert not has_model_code({"auto_map": {"AutoConfig": "c.Y", "AutoTokenizer": "t.Z"}})
