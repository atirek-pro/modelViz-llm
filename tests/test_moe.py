"""Mixture-of-experts: viewing, steering and editing a model whose experts are fused tensors."""
import torch


def test_moe_view(client, tiny_mixtral):
    d = client.get("/api/model", params={"source": str(tiny_mixtral)}).json()
    b = d["summary"]["breakdown"]
    assert b["unused"] == 0 and b["parameters"] == d["summary"]["total_params"]
    g = client.get("/api/graph", params={"source": str(tiny_mixtral)}).json()
    assert "error" not in g and len(g["nodes"]) > 20


def test_moe_steer_and_edit_experts(client, tiny_mixtral):
    s = str(tiny_mixtral)
    info = client.post("/api/steer/load", json={"source": s}).json()
    assert info["num_layers"] == 2                         # the block stack, not the expert lists
    client.post("/api/steer/edits-reset", json={"source": s})
    from model_viz.interpret import steering
    m = steering.loaded(s)
    fused = next(n for n, p in m.params.items() if p.ndim == 3)          # [experts, …]
    t = client.get("/api/steer/target", params={"source": s, "target": fused}).json()
    assert t["dims"][0]["meaning"] == "expert" and t["dims"][0]["size"] == 4
    orig = m.params[fused].detach().cpu().clone()
    r = client.post("/api/steer/edits", json={"source": s, "tensor": fused, "op": "slice_zero", "args": {"dim": 0, "index": "2"}})
    assert r.status_code == 200, r.text
    w = m.params[fused].detach().cpu()
    assert float(w[2].abs().sum()) == 0 and torch.equal(w[1], orig[1])
    v = client.post("/api/steer/vector", json={"source": s, "positive": ["I love this"], "negative": ["I hate this"]}).json()
    g = client.post("/api/steer/generate", json={"source": s, "vector_id": v["id"], "prompt": "Tell me about the moon",
                                                 "layer": "1", "strength": 1.0, "max_new_tokens": 4}).json()
    assert "steered" in g and "baseline" in g
    a = client.post("/api/analyze", json={"source": s, "prompt": "The capital of France", "chat": False}).json()
    assert len(a["layers"]) == 3
    client.post("/api/steer/edits-reset", json={"source": s})


def test_moe_routing_view(client, tiny_mixtral):
    s = str(tiny_mixtral)
    client.post("/api/steer/load", json={"source": s})
    client.post("/api/steer/edits-reset", json={"source": s})
    a = client.post("/api/analyze", json={"source": s, "prompt": "The capital of France", "chat": False}).json()
    r = a["routing"]
    assert r["num_experts"] == 4 and r["top_k"] == 2 and len(r["layers"]) == 2
    T = len(a["tokens"])
    L0 = r["layers"][0]
    assert len(L0["top"]) == T and all(len(t) == 2 for t in L0["top"]) and sum(L0["load"]) == 2 * T
    assert len(L0["expert_params"]) == 2
    p = client.get("/api/analyze/routing", params={"id": a["id"], "layer": 1}).json()["probs"]
    assert len(p) == T and abs(sum(p[0]) - 1) < 1e-2
