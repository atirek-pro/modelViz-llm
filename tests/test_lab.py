"""The Python API (model_viz.Model): same engine as the web app."""
import numpy as np


def test_python_api(tiny_llama):
    from model_viz import Model
    m = Model(str(tiny_llama))
    assert m.summary["total_params"] > 0 and "LlamaForCausalLM" in repr(m)
    assert {l["kind"] for l in m.layers()} >= {"attention", "mlp", "norm", "embedding"}
    w = m.tensor("model.layers.0.self_attn.q_proj.weight")
    assert isinstance(w, np.ndarray) and w.shape == m.tensors()["model.layers.0.self_attn.q_proj.weight"][1]
    assert m.graph()["nodes"]
    m.load()
    assert len(m.analyze("I love this")["layers"]) == m.config["num_layers"] + 1
    p = m.patch("I love this", "and", corrupted="I hate this", wrong="is", mode="residual")
    assert p["grids"]["residual"].shape == (m.config["num_layers"], len(p["tokens"]))
    v = m.steering_vector(["I love this"], ["I hate this"])
    g = m.generate("Tell me about the moon", vector=v, layers="1", strength=1.0, max_new_tokens=3, chat=False)
    assert "baseline" in g and "steered" in g
    m.edit("model.layers.0.mlp", "scale", factor=0.5)
    assert len(m.edits) == 1
    m.reset_edits()
    assert m.edits == []


def test_experiments_roundtrip(client, tiny_llama):
    """Save (with captured edits) -> list -> apply on a fresh state -> Python script -> delete."""
    s = str(tiny_llama)
    client.post("/api/steer/load", json={"source": s})
    client.post("/api/steer/edits-reset", json={"source": s})
    client.post("/api/steer/edits", json={"source": s, "tensor": "model.layers.0.mlp", "op": "scale", "args": {"factor": 0.5}})
    exp = {"format": "model_viz.experiment", "version": 1, "name": "t-exp", "note": "test", "model": {"source": s, "commit": None},
           "edits": [], "steering": {"positive": ["I love this"], "negative": ["I hate this"], "layers": "1", "strength": 1.0,
                                     "prompt": "Tell me about the moon", "max_new_tokens": 3, "chat": False},
           "analysis": {"prompt": "I love this", "chat": False},
           "patching": {"clean": "I love this", "answer": "and", "corrupted": "I hate this", "wrong": "is", "mode": "residual"}}
    r = client.post("/api/experiments", json={"experiment": exp, "capture": True}).json()
    assert r["name"] == "t-exp" and len(r["experiment"]["edits"]) == 1
    assert any(x["name"] == "t-exp" for x in client.get("/api/experiments").json()["experiments"])
    client.post("/api/steer/edits-reset", json={"source": s})
    a = client.post("/api/experiments/apply", json={"experiment": r["experiment"]}).json()
    assert len(a["edits"]) == 1 and a["vector"]["layers"]
    code = client.post("/api/experiments/python", json={"experiment": r["experiment"]}).json()["code"]
    assert "m.edit('model.layers.0.mlp', 'scale', factor=0.5)" in code and "m.patch(" in code
    compile(code, "exp.py", "exec")
    bad = client.post("/api/experiments", json={"experiment": {"name": "x"}})
    assert bad.status_code == 400
    # the Python API reads the same file
    from model_viz import Experiment
    e = Experiment.load("t-exp")
    out = e.run()
    assert {"steering", "analysis", "patching"} <= set(out)
    assert client.delete("/api/experiments/t-exp").json() == {"deleted": True}
    client.post("/api/steer/edits-reset", json={"source": s})
