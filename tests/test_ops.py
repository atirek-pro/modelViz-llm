"""Compare / merge / blend / GGUF, Rust vs numpy, and the built-in NF4 QLoRA."""

import json

import numpy as np
import pytest
import torch

from model_viz.ops import model_ops as ops
from model_viz.training import nf4


@pytest.fixture(params=["rust", "numpy"])
def backend(request, monkeypatch):
    if request.param == "rust":
        if ops._core is None:
            pytest.skip("Rust core not installed")
    else:
        monkeypatch.setattr(ops, "_core", None)
    return request.param


def test_diff_finds_exactly_the_changed_tensor(backend, tiny_llama, tiny_llama_variant):
    d = ops._diff_models(ops.local_source(str(tiny_llama)), ops.local_source(str(tiny_llama_variant)), lambda f, m: None)
    changed = [r["tensor"] for r in d["tensors"] if r["diff_norm"] > 0]
    assert changed == ["model.layers.1.mlp.down_proj.weight"]
    top = d["tensors"][0]
    assert top["relative_change"] == pytest.approx(1.0, rel=1e-3)      # x2 -> |2W - W| / |W| = 1
    assert top["cosine"] == pytest.approx(1.0, abs=1e-6)


def test_identical_models_have_no_change(backend, tiny_llama):
    d = ops._diff_models(ops.local_source(str(tiny_llama)), ops.local_source(str(tiny_llama)), lambda f, m: None)
    assert d["summary"]["tensors_changed"] == 0


def test_lora_merge_matches_formula(backend, tiny_llama, tmp_path):
    from safetensors.numpy import save_file
    from safetensors.torch import load_file
    name = "model.layers.0.self_attn.q_proj"
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((4, 64)).astype(np.float32), rng.standard_normal((64, 4)).astype(np.float32)
    ad = tmp_path / "adapter"
    ad.mkdir()
    save_file({f"base_model.model.{name}.lora_A.weight": A, f"base_model.model.{name}.lora_B.weight": B}, str(ad / "adapter_model.safetensors"))
    (ad / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}))
    r = ops.merge_lora(str(tiny_llama), str(ad), str(tmp_path / "out"))
    W = load_file(str(tiny_llama / "model.safetensors"))[f"{name}.weight"].float().numpy()
    M = load_file(str(tmp_path / "out" / "model.safetensors"))[f"{name}.weight"].float().numpy()
    assert r["merged_modules"] == 1 and np.allclose(M, W + 2.0 * B @ A, atol=1e-4)


def test_blends(backend, tiny_llama, tiny_llama_variant):
    from safetensors.torch import load_file
    k = "model.layers.1.mlp.down_proj.weight"
    a = load_file(str(tiny_llama / "model.safetensors"))[k].float()
    out = ops.blend_models([str(tiny_llama), str(tiny_llama_variant)], "linear", [0.5, 0.5], out_dtype="F32", label="t")
    m = load_file(out["path"] + "/model.safetensors")[k].float()
    assert torch.allclose(m, 1.5 * a, atol=1e-5)                     # (a + 2a) / 2
    s0 = ops.blend_models([str(tiny_llama), str(tiny_llama_variant)], "slerp", t=0.0, out_dtype="F32", label="s")
    assert torch.allclose(load_file(s0["path"] + "/model.safetensors")[k].float(), a, atol=1e-5)


def test_gguf_quantisers_match_llama_cpp_reference():
    gguf = pytest.importorskip("gguf")
    if ops._core is None:
        pytest.skip("Rust core not installed")
    x = (np.random.default_rng(1).standard_normal((8, 256)) * 0.02).astype(np.float32)
    for name, fn in (("Q8_0", ops._core.quantize_q8_0), ("Q4_0", ops._core.quantize_q4_0)):
        assert fn(x.tobytes(), "F32") == gguf.quants.quantize(x, getattr(gguf.GGMLQuantizationType, name)).tobytes()


@pytest.mark.slow
def test_gguf_export_round_trip(tiny_llama):
    pytest.importorskip("gguf")
    if ops.llama_converter() is None:
        pytest.skip("GGUF export uses llama.cpp's converter (make llama-cpp); not installed here")
    from model_viz.formats.loaders import open_source
    g = ops.export_gguf(str(tiny_llama), "Q8_0", label="t")
    src = open_source(g["path"])
    assert src.kind == "local-gguf" and src.config["model_type"] == "llama"
    assert "blk.0.attn_q.weight" in src.tensors and src.tensors["blk.0.attn_q.weight"].dtype == "Q8_0"
    arr, _ = src.load("blk.2.ffn_down.weight", 1 << 30)
    assert arr.shape == (64, 128) and np.isfinite(arr).all()


def test_nf4_layer():
    w = torch.randn(64, 128) * 0.02
    p, a = nf4.quantize_nf4(w)
    d = nf4.dequantize_nf4(p, a, w.shape, torch.float32)
    assert float((d - w).norm() / w.norm()) < 0.12
    lin = torch.nn.Linear(128, 64)
    q = nf4.QLoRALinear(lin, r=4, alpha=8, dropout=0.0, compute_dtype=torch.float32)
    x = torch.randn(3, 128)
    assert torch.allclose(q(x), torch.nn.functional.linear(x, q.dequantized_weight(), lin.bias), atol=1e-5)
    with torch.no_grad():
        q.lora_B.normal_(0, 0.1)
    assert torch.allclose(q.merged_linear()(x), q(x), atol=1e-4)
