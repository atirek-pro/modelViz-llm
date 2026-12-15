"""Sentence-embedding models: BERT-style block classification and the modules.json stages."""

import json
import shutil

import pytest
import torch


@pytest.fixture(scope="session")
def tiny_bert_st(tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import BertConfig, BertModel
    d = tmp_path_factory.mktemp("tiny_bert_st")
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=64, max_position_embeddings=64)).save_pretrained(d)
    (d / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense"},
        {"idx": 3, "name": "3", "path": "3_Normalize", "type": "sentence_transformers.models.Normalize"}]))
    (d / "1_Pooling").mkdir()
    (d / "1_Pooling" / "config.json").write_text(json.dumps({"word_embedding_dimension": 32, "pooling_mode_mean_tokens": True}))
    (d / "2_Dense").mkdir()
    (d / "2_Dense" / "config.json").write_text(json.dumps({"in_features": 32, "out_features": 16, "bias": True}))
    save_file({"linear.weight": torch.randn(16, 32), "linear.bias": torch.zeros(16)}, str(d / "2_Dense" / "model.safetensors"))
    (d / "3_Normalize").mkdir()
    return d


def test_bert_block_parts_are_classified(client, tiny_bert_st):
    d = client.get("/api/model", params={"source": str(tiny_bert_st)}).json()
    enc = next(n for n in d["tree"]["children"] if n["name"] == "encoder")
    blk = enc["children"][0]["children"][0]
    kinds = {c["name"]: c["kind"] for c in blk["children"] if not c.get("weightless")}
    assert kinds == {"attention": "attention", "intermediate": "mlp", "output": "mlp"}


def test_sentence_embedding_stages(client, tiny_bert_st):
    s = str(tiny_bert_st)
    d = client.get("/api/model", params={"source": s}).json()
    c = d["summary"]["config"]
    assert c["pooling"] == "mean" and c["embedding_dim"] == 16 and c["normalized"]
    top = {n["name"]: n for n in d["tree"]["children"]}
    assert top["1_Pooling"]["weightless"] and top["3_Normalize"]["kind"] == "norm"
    assert top["2_Dense"]["kind"] == "head" and top["2_Dense"]["cls"] == "Dense"
    st = client.get("/api/tensor", params={"source": s, "name": "2_Dense.linear.weight"}).json()
    assert st["shape"] == [16, 32]
    emb = client.get("/api/tensor", params={"source": s, "name": "embeddings.word_embeddings.weight"}).json()
    assert emb["shape"] == [100, 32] and "heatmap" in emb
    g = client.get("/api/graph", params={"source": s}).json()
    labels = [n["label"] for n in g["nodes"]]
    assert labels[-4:] == ["1_Pooling", "2_Dense", "3_Normalize", "sentence embedding"]
