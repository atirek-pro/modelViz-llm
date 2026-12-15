"""The HTTP API, end to end, on the tiny offline model."""

import time

import pytest

from conftest import jsonl


def wait_task(client, t, timeout=120):
    end = time.time() + timeout
    while t["status"] == "running" and time.time() < end:
        time.sleep(0.2)
        t = client.get(f"/api/ops/tasks/{t['id']}").json()
    return t


def wait_job(client, j, timeout=300):
    end = time.time() + timeout
    while j["status"] in ("queued", "running") and time.time() < end:
        time.sleep(0.5)
        j = client.get(f"/api/tuning/jobs/{j['id']}").json()
    return j


def test_model_tensor_graph(client, tiny_llama):
    s = str(tiny_llama)
    d = client.get("/api/model", params={"source": s}).json()
    assert d["summary"]["config"]["num_layers"] == 3 and d["summary"]["arch"]["available"]
    st = client.get("/api/tensor", params={"source": s, "name": "model.layers.0.mlp.up_proj.weight"}).json()
    assert st["shape"] == [128, 64] and "histogram" in st and "heatmap" in st
    g = client.get("/api/graph", params={"source": s}).json()
    assert "error" not in g and len(g["blocks"]) == 3
    again = client.get("/api/model", params={"source": s}).json()       # served from the cache now
    assert again["tree"] == d["tree"]


def test_weightless_modules_and_activation(client, tiny_llama):
    d = client.get("/api/model", params={"source": str(tiny_llama)}).json()
    assert d["summary"]["config"]["activation"] == "silu"
    model = d["tree"]["children"][0]
    mlp = next(c for c in model["children"] if c["name"] == "layers")["children"][0]
    mlp = next(c for c in mlp["children"] if c["name"] == "mlp")
    names = [c["name"] for c in mlp["children"]]
    # the order they actually run in: down_proj(act_fn(gate_proj(x)) * up_proj(x))
    assert names == ["gate_proj", "act_fn", "up_proj", "down_proj"]
    act = next(c for c in mlp["children"] if c["name"] == "act_fn")
    assert act["weightless"] and act["kind"] == "activation" and act["params"] == 0 and mlp["kind"] == "mlp"
    assert any(c["name"] == "rotary_emb" and c["weightless"] for c in model["children"])


def test_errors_are_readable(client):
    r = client.get("/api/model", params={"source": "/no/such/path"})
    assert r.status_code == 400 and "Path not found" in r.json()["detail"]


def test_file_browser(client, tiny_llama):
    d = client.get("/api/fs/list", params={"path": str(tiny_llama.parent)}).json()
    entry = next(e for e in d["entries"] if e["path"] == str(tiny_llama))
    assert entry["loadable"] and "safetensors" in entry["loadable"]
    assert client.get("/api/fs/list", params={"path": "/no/such/dir"}).status_code == 404


def test_steering_edits_and_activations(client, tiny_llama):
    s = str(tiny_llama)
    info = client.post("/api/steer/load", json={"source": s}).json()
    assert info["num_layers"] == 3
    v = client.post("/api/steer/vector", json={"source": s, "positive": ["I love this"], "negative": ["I hate this"]}).json()
    assert len(v["layers"]) == 3
    g = client.post("/api/steer/generate", json={"source": s, "vector_id": v["id"], "prompt": "Tell me about the moon",
                                                 "layer": "0-2", "strength": 1.0, "max_new_tokens": 5}).json()
    assert g["layer"] == "0,1,2"
    e = client.post("/api/steer/edits", json={"source": s, "tensor": "model.layers.1.self_attn.o_proj.weight",
                                              "op": "slice_zero", "args": {"dim": 1, "index": "h0-3"}}).json()
    assert e["edit"]["tensor_change"] == pytest.approx(1.0)
    bad = client.post("/api/steer/edits", json={"source": s, "tensor": "model.layers.1.self_attn.o_proj.weight",
                                                "op": "slice_zero", "args": {"dim": 1, "index": "h9"}})
    assert bad.status_code == 400
    a = client.post("/api/analyze", json={"source": s, "prompt": "The capital of France", "chat": False}).json()
    assert len(a["layers"]) == 4 and a["edits_active"] == 1
    assert a["neuron_count"] == 128 and all(n is not None for n in a["neurons"])
    assert len(a["neurons"][0]["top"][0]) == 6 and 0 <= a["neurons"][0]["near_zero"][0] <= 1
    nh = client.get("/api/analyze/neurons", params={"id": a["id"], "layer": 2}).json()
    assert nh["neurons"] == 128 and len(nh["values"]) == len(a["tokens"])
    att = client.get("/api/analyze/attention", params={"id": a["id"], "layer": 1}).json()
    assert att["heads"] == 4 and abs(sum(att["weights"][0][-1]) - 1) < 1e-2
    client.post("/api/steer/edits-reset", json={"source": s})
    t = client.post("/api/tokenize", json={"source": s, "text": "Arrr, matey!"}).json()
    assert t["count"] > 0


def test_dataset_validation(client):
    r = client.post("/api/tuning/datasets", json={"name": "d.jsonl", "content": jsonl([{"prompt": "a", "completion": "b"}]) + "\n{bad json}"}).json()
    assert r["num_examples"] == 1 and r["errors"][0]["line"] == 2
    r = client.post("/api/tuning/datasets", json={"name": "p.jsonl", "content": jsonl([{"prompt": "a", "chosen": "b", "rejected": "c"}])}).json()
    assert r["num_preference"] == 1


@pytest.mark.slow
@pytest.mark.parametrize("method", ["lora", "qlora"])
def test_tuning_job(client, tiny_llama, method):
    rows = [{"prompt": f"Tell me about the moon {i}", "completion": "Arrr, matey! Yo ho ho!"} for i in range(12)]
    ds = client.post("/api/tuning/datasets", json={"name": "t.jsonl", "content": jsonl(rows)}).json()["id"]
    j = client.post("/api/tuning/jobs", json={"base_model": str(tiny_llama), "train_dataset": ds, "validation_dataset": ds,
                                              "method": method, "epochs": 2, "batch_size": 4, "max_seq_len": 64,
                                              "learning_rate": 3e-3}).json()
    j = wait_job(client, j)
    assert j["status"] == "completed", j["error"]
    assert j["train_loss"][-1][1] < j["train_loss"][0][1]
    assert j["eval"]["final_perplexity"] < j["eval"]["base_perplexity"]
    d = client.post("/api/ops/diff", json={"a": str(tiny_llama), "b": j["final_model"]}).json()
    d = wait_task(client, d)
    assert d["status"] == "completed" and d["result"]["summary"]["tensors_changed"] > 0


@pytest.mark.slow
def test_qlora_conv1d_gpt2(client, tiny_gpt2_tok):
    """Built-in QLoRA on GPT-2, whose layers are transformers' Conv1D ([in, out] weights)."""
    import json
    from pathlib import Path
    from safetensors import safe_open
    rows = [{"prompt": f"Tell me about the moon {i}", "completion": "Arrr, matey! Yo ho ho!"} for i in range(12)]
    ds = client.post("/api/tuning/datasets", json={"name": "g.jsonl", "content": jsonl(rows)}).json()["id"]
    j = client.post("/api/tuning/jobs", json={"base_model": str(tiny_gpt2_tok), "train_dataset": ds, "validation_dataset": ds,
                                              "method": "qlora", "epochs": 2, "batch_size": 4, "max_seq_len": 64,
                                              "learning_rate": 3e-3}).json()
    j = wait_job(client, j)
    assert j["status"] == "completed", j["error"]
    assert j["train_loss"][-1][1] < j["train_loss"][0][1]
    final = Path(j["final_model"])
    cfg = json.loads((final / "adapter" / "adapter_config.json").read_text())
    assert cfg["fan_in_fan_out"] is True and "c_attn" in cfg["target_modules"]
    with safe_open(str(next(final.glob("*.safetensors"))), "pt") as f:
        key = next(k for k in f.keys() if k.endswith("h.0.attn.c_attn.weight"))
        n_embd = f.get_slice(key).get_shape()[0]
        assert f.get_slice(key).get_shape() == [n_embd, 3 * n_embd]     # merged back in GPT-2's own layout


@pytest.mark.slow
def test_dpo_job(client, tiny_llama):
    rows = [{"prompt": f"Tell me about the sea {i}", "chosen": "Arrr, the sea!", "rejected": "The sea is water."} for i in range(8)]
    ds = client.post("/api/tuning/datasets", json={"name": "p.jsonl", "content": jsonl(rows)}).json()["id"]
    j = client.post("/api/tuning/jobs", json={"base_model": str(tiny_llama), "train_dataset": ds, "task": "dpo",
                                              "method": "lora", "epochs": 3, "batch_size": 4, "max_seq_len": 64,
                                              "learning_rate": 3e-3}).json()
    j = wait_job(client, j)
    assert j["status"] == "completed", j["error"]
    assert j["train_loss"][0][1] == pytest.approx(0.6931, abs=1e-3)   # log 2: policy == reference at the start
    assert j["reward_acc"][-1][1] >= 0.75


def test_generic_edits(client, tiny_llama):
    """One set of edits for every parameter; dimension meaning comes from the module type."""
    import torch
    s = str(tiny_llama)
    client.post("/api/steer/load", json={"source": s})
    client.post("/api/steer/edits-reset", json={"source": s})
    tg = lambda t: client.get("/api/steer/target", params={"source": s, "target": t}).json()
    emb = tg("model.embed_tokens.weight")
    assert emb["module_class"] == "Embedding" and emb["dims"][0]["words"]
    down = tg("model.layers.0.mlp.down_proj.weight")
    assert [d["meaning"] for d in down["dims"]] == ["output feature", "input feature"]
    assert tg("model.layers.0.self_attn.q_proj.weight")["dims"][0]["heads"]["count"] > 1
    mod = tg("model.layers.0.mlp")
    assert mod["kind"] == "module" and mod["count"] == 3
    targets = client.get("/api/steer/targets", params={"source": s}).json()
    assert "model.layers.0.input_layernorm.weight" in targets["params"] and "model.layers.0" in targets["modules"]

    from model_viz.interpret import steering
    m = steering.loaded(s)
    P = lambda n: m.params[n].detach().cpu()
    add = lambda t, op, **a: client.post("/api/steer/edits", json={"source": s, "tensor": t, "op": op, "args": a})
    assert add("model.embed_tokens.weight", "slice_copy", dim=0, source="#5", index="#7").status_code == 200
    assert torch.equal(P("model.embed_tokens.weight")[7], P("model.embed_tokens.weight")[5])
    add("model.layers.0.mlp.down_proj.weight", "slice_zero", dim=1, index="3")
    assert float(P("model.layers.0.mlp.down_proj.weight")[:, 3].abs().sum()) == 0
    add("model.layers.0.input_layernorm.weight", "fill", value=1)
    assert torch.all(P("model.layers.0.input_layernorm.weight") == 1)
    add("model.layers.1.self_attn.q_proj.weight", "slice_swap", dim=0, a="h0", b="h1")
    before = m.originals["model.layers.1.self_attn.q_proj.weight"]
    hd = tg("model.layers.1.self_attn.q_proj.weight")["dims"][0]["heads"]["size"]
    assert torch.equal(P("model.layers.1.self_attn.q_proj.weight")[:hd], before[hd:2 * hd])
    # a whole module: every parameter scaled
    up0 = P("model.layers.2.mlp.up_proj.weight").clone()
    r = add("model.layers.2.mlp", "scale", factor=0.5).json()["edit"]
    assert len(r["params"]) == 3
    assert torch.allclose(P("model.layers.2.mlp.up_proj.weight"), m.originals["model.layers.2.mlp.up_proj.weight"] * 0.5)
    # bad requests are refused
    assert add("model.layers.2.mlp", "slice_zero", dim=0, index="0").status_code == 400
    assert add("model.layers.0.input_layernorm.weight", "slice_zero", dim=1, index="0").status_code == 400
    assert add("model.layers.0.mlp.up_proj.weight", "slice_zero", dim=1, index="cat").status_code == 400  # not the vocab dim
    client.post("/api/steer/edits-reset", json={"source": s})
    assert torch.equal(P("model.layers.2.mlp.up_proj.weight"), up0)


def test_downloads_api(client, tiny_llama):
    from model_viz.core import downloads
    assert downloads.ensure_downloaded(str(tiny_llama)) == str(tiny_llama)        # local folders: nothing to fetch
    assert client.get("/api/downloads").json() == {"downloads": []}
    assert client.post("/api/downloads/cancel", json={"spec": "nobody/nothing"}).json() == {"cancelled": False}


@pytest.mark.parametrize("mode", ["residual", "sublayers", "heads"])
def test_activation_patching(client, tiny_llama, mode):
    s = str(tiny_llama)
    client.post("/api/steer/load", json={"source": s})
    client.post("/api/steer/edits-reset", json={"source": s})
    r = client.post("/api/patch", json={"source": s, "clean": "I love this", "corrupted": "I hate this",
                                        "answer": "and", "wrong": "is", "mode": mode})
    assert r.status_code == 200, r.text
    d = r.json()
    L, T = d["num_layers"], len(d["tokens"])
    for grid in d["grids"].values():
        assert len(grid) == L
        assert all(len(row) == (d["num_heads"] if mode == "heads" else T) for row in grid)
    if mode == "residual":     # restoring the whole residual stream at the last token of the last block = clean run
        assert abs(d["grids"]["residual"][L - 1][T - 1] - 1.0) < 1e-3
    # causal tracing (noise on a subject) and clear errors
    t = client.post("/api/patch", json={"source": s, "clean": "The capital of France is", "subject": "France", "answer": "Paris"}).json()
    assert t["noised_positions"] and len(t["grids"]["residual"]) == L
    bad = client.post("/api/patch", json={"source": s, "clean": "Hi", "corrupted": "Hello there my friend", "answer": "x"})
    assert bad.status_code == 400 and "same number of tokens" in bad.json()["detail"]


@pytest.mark.slow
def test_tuning_advanced_settings_and_job_housekeeping(client, tiny_llama):
    import json
    from pathlib import Path
    rows = [{"prompt": f"Tell me about the moon {i}", "completion": "Arrr, matey! Yo ho ho!"} for i in range(12)]
    ds = client.post("/api/tuning/datasets", json={"name": "a.jsonl", "content": jsonl(rows)}).json()["id"]
    base = {"base_model": str(tiny_llama), "train_dataset": ds, "epochs": 3, "batch_size": 2, "max_seq_len": 64, "learning_rate": 3e-3}
    # LoRA with every new option
    j = client.post("/api/tuning/jobs", json={**base, "method": "lora", "use_rslora": True, "use_dora": True, "lr_scheduler": "linear",
                                              "max_steps": 3, "neftune_alpha": 5, "train_on_prompt": True, "weight_decay": 0.01,
                                              "max_grad_norm": 0.5, "gradient_checkpointing": "on", "warmup_ratio": 0.1, "seed": 7}).json()
    j = wait_job(client, j)
    assert j["status"] == "completed", j["error"]
    assert j["step"] == 3 and j["total_steps"] == 3               # max_steps stops early
    cfg = json.loads((Path(j["final_model"]) / "adapter" / "adapter_config.json").read_text())
    assert cfg["use_rslora"] and cfg["use_dora"]
    assert (Path(j["final_model"]) / "config.json").exists()      # DoRA merged in memory (exact)
    # built-in QLoRA with rsLoRA
    q = wait_job(client, client.post("/api/tuning/jobs", json={**base, "method": "qlora", "use_rslora": True, "max_steps": 2}).json())
    assert q["status"] == "completed", q["error"]
    assert json.loads((Path(q["final_model"]) / "adapter" / "adapter_config.json").read_text())["use_rslora"]
    # invalid combinations are refused with a reason
    bad = client.post("/api/tuning/jobs", json={**base, "method": "qlora", "use_dora": True})
    assert bad.status_code == 400 and "plain LoRA" in bad.json()["detail"]
    assert client.post("/api/tuning/jobs", json={**base, "lr_scheduler": "nope"}).status_code == 400
    # archive / unarchive / delete
    assert client.post(f"/api/tuning/jobs/{j['id']}/archive", json={"archived": True}).json()["archived"]
    assert j["id"] not in [x["id"] for x in client.get("/api/tuning/jobs").json()]
    assert j["id"] in [x["id"] for x in client.get("/api/tuning/jobs", params={"archived": True}).json()]
    client.post(f"/api/tuning/jobs/{j['id']}/archive", json={"archived": False})
    assert j["id"] in [x["id"] for x in client.get("/api/tuning/jobs").json()]
    assert client.get(f"/api/tuning/jobs/{q['id']}/size").json()["bytes"] > 0
    d = client.delete(f"/api/tuning/jobs/{q['id']}").json()
    assert d["freed_bytes"] > 0 and not Path(q["output_dir"]).exists()
    assert client.get(f"/api/tuning/jobs/{q['id']}").status_code == 400


def test_dataset_sql_explorer(client):
    import json
    rows = [{"prompt": "What is 2+2?", "completion": "4"}, {"prompt": "What is 2+2?", "completion": "Four"},
            {"prompt": "Name a colour", "chosen": "Blue", "rejected": "Table"}]
    d = client.post("/api/tuning/datasets", json={"name": "s.jsonl", "content": "\n".join(json.dumps(r) for r in rows)}).json()
    x = client.get(f"/api/tuning/datasets/{d['id']}/explore").json()
    assert x["examples"] == 3 and {"Summary", "Duplicates"} <= set(x["presets"])
    q = lambda sql: client.post(f"/api/tuning/datasets/{d['id']}/query", json={"sql": sql})   # noqa: E731
    assert q(x["presets"]["Duplicates"]).json()["rows"] == [["What is 2+2?", 2]]
    assert q("SELECT count(*) FROM raw").json()["rows"] == [[3]]
    assert q("SELECT * FROM read_csv('/etc/hosts')").status_code == 400          # no file access
    assert q("SET enable_external_access = true").status_code == 400             # configuration locked


def test_pack_examples_and_bnb_settings():
    import torch
    from model_viz.training.tuning import TuningConfig, bnb_config_kwargs, pack_examples
    exs = [([1, 2, 3], [-100, 2, 3]), ([4, 5], [-100, 5]), ([6, 7, 8, 9], [-100, -100, 8, 9]), ([10], [10])]
    packed = pack_examples(exs, max_len=6)
    assert all(len(ids) <= 6 for ids, _, _ in packed)
    assert sorted(t for ids, _, _ in packed for t in ids) == list(range(1, 11))      # every token kept once
    for ids, lab, pos in packed:
        starts = [i for i, p in enumerate(pos) if p == 0]
        assert all(lab[i] == -100 for i in starts)          # never predict across an example boundary
    assert len(packed) < len(exs)
    cfg = TuningConfig(base_model="x", train_dataset="d", qlora_quant_type="fp4", qlora_double_quant=False, qlora_compute_dtype="fp16")
    kw = bnb_config_kwargs(cfg, torch.bfloat16)
    assert kw == {"load_in_4bit": True, "bnb_4bit_quant_type": "fp4", "bnb_4bit_use_double_quant": False, "bnb_4bit_compute_dtype": torch.float16}


@pytest.mark.slow
def test_packing_optimizers_eval_steps_early_stopping(client, tiny_llama):
    rows = [{"prompt": f"Tell me about the moon {i}", "completion": "Arrr, matey!"} for i in range(16)]
    ds = client.post("/api/tuning/datasets", json={"name": "p.jsonl", "content": jsonl(rows)}).json()["id"]
    base = {"base_model": str(tiny_llama), "train_dataset": ds, "validation_dataset": ds, "batch_size": 2, "max_seq_len": 128,
            "learning_rate": 3e-3, "method": "lora"}
    j = wait_job(client, client.post("/api/tuning/jobs", json={
        **base, "epochs": 5, "packing": True, "optimizer": "adafactor", "eval_steps": 2,
        "early_stopping_patience": 2, "early_stopping_min_delta": 100.0, "load_best_at_end": True}).json())
    assert j["status"] == "completed", j["error"]
    assert 0 < j["num_packed"] < j["num_train"]                          # several examples per sequence
    assert j["stopped_early"] and j["step"] < j["total_steps"]           # min_delta=100: nothing counts as better
    assert [v[0] for v in j["val_loss"]][:3] == [2, 4, 6]               # evaluated every 2 steps
    assert j["final_from_step"] == j["best_step"] == 2                   # best adapter restored
    s = wait_job(client, client.post("/api/tuning/jobs", json={**base, "epochs": 1, "optimizer": "sgd", "max_steps": 2}).json())
    assert s["status"] == "completed", s["error"]
    # refused with a reason
    for bad, why in [({"optimizer": "adamw_8bit"}, "NVIDIA"), ({"method": "qlora", "qlora_quant_type": "fp4"}, "NVIDIA"),
                     ({"task": "dpo", "packing": True}, "DPO"), ({"early_stopping_patience": 2, "validation_dataset": None}, "validation"),
                     ({"method": "full", "load_best_at_end": True}, "LoRA")]:
        r = client.post("/api/tuning/jobs", json={**base, **bad})
        assert r.status_code == 400 and why in r.json()["detail"], (bad, r.json())


def test_colab_helper_launch_and_stop():
    """The Colab helper starts the app in a background thread and stops it (here: not on Colab)."""
    import json
    import urllib.request

    from model_viz import colab
    assert not colab.in_colab()
    root = colab.setup()                      # storage already configured by the tests: keeps it
    s = colab.launch(port=8793, window="none")
    try:
        d = json.loads(urllib.request.urlopen("http://127.0.0.1:8793/api/storage", timeout=5).read())
        assert d["models_root"] == str(root)
        assert colab.gpu()["device"] in ("cuda", "mps", "cpu")
    finally:
        colab.stop(s)


def test_access_token_for_remote_use(client, monkeypatch):
    """With MODEL_VIZ_TOKEN set (remote GPU behind a tunnel), /api needs the token; the page itself doesn't."""
    monkeypatch.setenv("MODEL_VIZ_TOKEN", "t0ken")
    assert client.get("/api/tuning/info").status_code == 401
    assert client.get("/api/tuning/info", headers={"X-ModelViz-Token": "wrong"}).status_code == 401
    assert client.get("/api/tuning/info", headers={"X-ModelViz-Token": "t0ken"}).status_code == 200
    assert client.get("/api/tuning/info", headers={"Authorization": "Bearer t0ken"}).status_code == 200
    assert client.get("/").status_code == 200
    monkeypatch.delenv("MODEL_VIZ_TOKEN")
    assert client.get("/api/tuning/info").status_code == 200
