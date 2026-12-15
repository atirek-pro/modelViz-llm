"""timm models, CTranslate2 (faster-whisper style) and Core ML (WhisperKit style) readers, offline."""
import json
import struct

import numpy as np


def _ct2_bytes(variables):
    def s(x):
        b = x.encode() + b"\0"
        return struct.pack("<H", len(b)) + b
    out = struct.pack("<I", 6) + s("WhisperSpec") + struct.pack("<I", 3) + struct.pack("<I", len(variables))
    for name, arr, code in variables:
        raw = arr.tobytes()
        out += s(name) + bytes([arr.ndim]) + b"".join(struct.pack("<I", d) for d in arr.shape) + bytes([code]) + struct.pack("<I", len(raw)) + raw
    return out + struct.pack("<I", 0)


def test_ctranslate2_reader(tmp_path):
    from model_viz.formats.loaders import open_source
    w = np.arange(12, dtype=np.float16).reshape(3, 4)
    q = np.array([[2, -4], [6, 8]], dtype=np.int8)
    scale = np.array([2.0, 4.0], dtype=np.float32)
    (tmp_path / "model.bin").write_bytes(_ct2_bytes([("encoder/layer_0/linear_0/weight", w, 4),
                                                     ("decoder/layer_0/linear_0/weight", q, 1),
                                                     ("decoder/layer_0/linear_0/weight_scale", scale, 0)]))
    src = open_source(str(tmp_path))
    assert type(src).__name__ == "CT2Source" and src.spec == "WhisperSpec"
    assert src.tensors["encoder.layer_0.linear_0.weight"].shape == (3, 4)
    arr, _ = src.load("encoder.layer_0.linear_0.weight", 1 << 20)
    assert np.array_equal(arr, w.astype(np.float32))
    deq, _ = src.load("decoder.layer_0.linear_0.weight", 1 << 20)
    assert np.allclose(deq, [[1, -2], [1.5, 2]])                     # int8 / per-row scale
    (tmp_path / "model.bin").write_bytes(_ct2_bytes([("a", w, 4)])[:-3])   # truncated -> refused, not misread
    import pytest
    with pytest.raises(Exception):
        open_source(str(tmp_path))


MIL = """program(1.0)
{
    func main<ios16>(tensor<fp16, [1, 4]> x) {
            tensor<fp16, [3, 4]> layers_0_fc_weight_to_fp16 = const()[name = tensor<string, []>("layers_0_fc_weight_to_fp16"), val = tensor<fp16, [3, 4]>(BLOBFILE(path = tensor<string, []>("@model_path/weights/weight.bin"), offset = tensor<uint64, []>(64)))];
            tensor<fp16, [1, 3]> h = linear(weight = layers_0_fc_weight_to_fp16, x = x)[name = tensor<string, []>("h")];
            tensor<fp16, [1, 3]> y = gelu(mode = m, x = h)[name = tensor<string, []>("y")];
            tensor<fp16, [1, 3]> out = reshape(shape = s, x = y)[name = tensor<string, []>("out")];
    } -> (out);
}
"""


def test_coreml_reader(tmp_path):
    from model_viz.formats.converted import _nice, mil_graph, parse_mil
    from model_viz.formats.loaders import open_source
    assert _nice("layers_0_self_attn_q_proj_weight_to_fp16") == "layers.0.self_attn_q_proj.weight"
    p = parse_mil(MIL)
    assert p["inputs"] == [("x", "tensor<fp16, [1, 4]>")] and p["outputs"] == ["out"]
    assert list(p["weights"]) == ["layers_0_fc_weight_to_fp16"] and [o["op"] for o in p["ops"]] == ["linear", "gelu", "reshape"]
    comp = tmp_path / "Encoder.mlmodelc"
    (comp / "weights").mkdir(parents=True)
    (comp / "model.mil").write_text(MIL)
    w = np.arange(12, dtype=np.float16).reshape(3, 4)
    blob = bytearray(64) + struct.pack("<IIQQ", 0xDEADBEEF, 1, w.nbytes, 128) + bytes(40) + w.tobytes()
    (comp / "weights" / "weight.bin").write_bytes(bytes(blob))
    src = open_source(str(tmp_path))
    assert type(src).__name__ == "CoreMLSource" and "Encoder.layers.0.fc.weight" in src.tensors
    arr, _ = src.load("Encoder.layers.0.fc.weight", 1 << 20)
    assert np.array_equal(arr, w.astype(np.float32))
    g = mil_graph(src)
    labels = [n["label"] for n in g["nodes"]]
    assert labels == ["x", "fc", "GELU", "out"]                       # reshape is a pass-through
    assert ["mod:Encoder.layers.0.fc", "op:Encoder:1"] in g["edges"] and g["blocks"][0]["path"] == "Encoder.layers.0"


def test_timm_model(tmp_path):
    import timm
    from safetensors.torch import save_file

    from model_viz.core import registry
    m = timm.create_model("resnet18", pretrained=False, num_classes=10)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"architecture": "resnet18", "num_classes": 10,
                                                       "pretrained_cfg": {"input_size": [3, 64, 64]}}))
    item = registry.open_model(str(tmp_path))
    assert item.summary["arch"]["name"] == "ResNet"
    g = registry.model_graph(str(tmp_path))
    assert "error" not in g and len(g["nodes"]) > 30
    kinds = {}

    def walk(n):
        if "tensor" in n:
            kinds[n["path"]] = n["kind"]
        for c in n.get("children", []):
            walk(c)
    walk(item.tree)
    assert kinds["conv1.weight"] == "embedding" and kinds["fc.weight"] == "head"
    assert kinds["layer1.0.bn1.weight"] == "norm" and kinds["layer1.0.conv1.weight"] == "other"


def test_architecture_from_another_model(tiny_llama, tmp_path, client):
    """A weights-only checkpoint (bare PyTorch state dict, no config) borrows a chosen model's architecture."""
    import torch
    from safetensors.torch import load_file
    sd = load_file(str(next(tiny_llama.glob("*.safetensors"))))
    torch.save(sd, tmp_path / "weights.pt")
    src = str(tmp_path / "weights.pt")
    before = client.get("/api/graph", params={"source": src}).json()
    assert "error" in before                                          # no config: nothing to trace
    r = client.post("/api/architecture_from", json={"source": src, "from_model": str(tiny_llama)})
    assert r.status_code == 200 and r.json()["architecture"]["available"]
    g = client.get("/api/graph", params={"source": src}).json()
    assert "error" not in g and len(g["nodes"]) > 20 and "chosen" in g.get("note", "")
    tree = client.get("/api/model", params={"source": src}).json()["tree"]
    kinds = {}

    def walk(n):
        if "tensor" in n:
            kinds[n["path"]] = n["kind"]
        for c in n.get("children", []):
            walk(c)
    walk(tree)
    assert kinds["model.layers.0.self_attn.q_proj.weight"] == "attention"    # linked: names match
    bad = client.post("/api/architecture_from", json={"source": src, "from_model": str(tmp_path / "nope")})
    assert bad.status_code == 400
