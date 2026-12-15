"""Experiments: one portable JSON file with everything needed to reproduce (and share) a finding.

    {
      "format": "model_viz.experiment", "version": 1, "name": "...", "note": "...", "created": "...",
      "model":    {"source": "org/name or path", "commit": "<hub sha>" | null},
      "edits":    [{"target", "op", "args", "enabled"}],                    # weight edits, in order
      "steering": {"positive": [...], "negative": [...], "layers": "6-8", "strength": 1.0,
                   "prompt": "...", "max_new_tokens": 60, "chat": true} | null,
      "analysis": {"prompt": "...", "chat": false} | null,
      "patching": {"clean", "answer", "corrupted", "wrong", "subject", "mode"} | null,
      "results":  {...snapshot of outputs when saved, so a shared file shows the finding before re-running...}
    }

Saved under MODELS_ROOT/experiments/. `apply()` restores it on the loaded model (edits re-applied exactly,
steering vector recomputed); `to_python()` writes the same experiment as a script for model_viz.Model.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

FORMAT, VERSION = "model_viz.experiment", 1


class ExperimentError(ValueError):
    pass


def _dir() -> Path:
    from model_viz.core.storage import MODELS_ROOT
    d = MODELS_ROOT / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "-", (name or "").strip()).strip("-.")[:80]
    if not s:
        raise ExperimentError("give the experiment a name")
    return s


def validate(exp: dict) -> dict:
    if not isinstance(exp, dict) or exp.get("format") != FORMAT:
        raise ExperimentError("not a model_viz experiment file (format field missing)")
    if int(exp.get("version", 0)) > VERSION:
        raise ExperimentError(f"this experiment was saved by a newer version (format {exp['version']})")
    if not (exp.get("model") or {}).get("source"):
        raise ExperimentError("the experiment names no model")
    for e in exp.get("edits") or []:
        if not {"target", "op"} <= set(e):
            raise ExperimentError("an edit is missing its target or op")
    return exp


def new(source: str, name: str, note: str = "", **parts) -> dict:
    exp = {"format": FORMAT, "version": VERSION, "name": name, "note": note,
           "created": time.strftime("%Y-%m-%d %H:%M"), "model": {"source": source, "commit": None},
           "edits": [], "steering": None, "analysis": None, "patching": None, "results": {}}
    exp.update({k: v for k, v in parts.items() if k in exp})
    return exp


def capture(exp: dict) -> dict:
    """Fill in what the server knows: the exact model commit and the loaded model's current edits."""
    from model_viz.core import registry
    from model_viz.interpret import steering
    src_spec = exp["model"]["source"]
    try:
        item = registry.open_model(src_spec)
        exp["model"]["commit"] = getattr(item.src, "sha", None)
    except registry.EngineError:
        pass
    sm = steering.loaded(src_spec)
    if sm is not None:
        exp["edits"] = [{"target": e.get("target", e["param"]), "op": e["op"], "args": e["args"], "enabled": e["enabled"],
                         "summary": e["summary"]} for e in sm.edits]
    return exp


def save(exp: dict) -> dict:
    exp = validate(exp)
    name = _safe(exp.get("name"))
    exp["name"] = name
    path = _dir() / f"{name}.json"
    path.write_text(json.dumps(exp, indent=1))
    return {"name": name, "path": str(path)}


def listing() -> list[dict]:
    out = []
    for f in sorted(_dir().glob("*.json"), key=lambda f: -f.stat().st_mtime):
        try:
            e = json.loads(f.read_text())
        except Exception:
            continue
        parts = [k for k in ("steering", "analysis", "patching") if e.get(k)] + (["edits"] if e.get("edits") else [])
        out.append({"name": f.stem, "model": (e.get("model") or {}).get("source"), "note": e.get("note", ""),
                    "created": e.get("created"), "parts": parts})
    return out


def get(name: str) -> dict:
    p = _dir() / f"{_safe(name)}.json"
    if not p.exists():
        raise ExperimentError(f"no experiment named {name}")
    return json.loads(p.read_text())


def delete(name: str) -> bool:
    p = _dir() / f"{_safe(name)}.json"
    if p.exists():
        p.unlink()
        return True
    return False


def apply(exp: dict) -> dict:
    """Restore an experiment on its model: load the weights, re-apply the edits exactly, recompute the
    steering vector. Returns {"edits", "vector", "commit_matches"}."""
    from model_viz.core import registry
    exp = validate(exp)
    src = exp["model"]["source"]
    sm = registry.steering_model(src, load=True)
    sm.reset_edits()
    for e in exp.get("edits") or []:
        new_e = sm.add_edit(e["target"], e["op"], e.get("args") or {})
        if e.get("enabled") is False:
            sm.set_edit(new_e["id"], enabled=False)
    vector = None
    st = exp.get("steering") or {}
    if st.get("positive") and st.get("negative"):
        vector = sm.compute_vector(st["positive"], st["negative"])
    commit = None
    try:
        commit = getattr(registry.open_model(src).src, "sha", None)
    except registry.EngineError:
        pass
    want = exp["model"].get("commit")
    return {"edits": sm.edits, "vector": vector, "commit_matches": (not want or not commit or want == commit),
            "commit": commit}


def to_python(exp: dict) -> str:
    """The experiment as a script for the Python API."""
    exp = validate(exp)
    r = repr
    lines = ['"""' + (exp.get("name") or "experiment") + (f": {exp['note']}" if exp.get("note") else "") + '"""',
             "from model_viz import Model", "",
             f"m = Model({r(exp['model']['source'])})" + (f"   # saved at commit {exp['model']['commit'][:10]}" if exp["model"].get("commit") else ""),
             "m.load()", "m.reset_edits()"]
    for e in exp.get("edits") or []:
        args = ", ".join(f"{k}={r(v)}" for k, v in (e.get("args") or {}).items())
        lines.append(f"m.edit({r(e['target'])}, {r(e['op'])}{', ' + args if args else ''})" + ("   # (disabled when saved)" if e.get("enabled") is False else ""))
    st = exp.get("steering")
    if st:
        lines += ["", f"v = m.steering_vector({r(st.get('positive', []))}, {r(st.get('negative', []))})",
                  f"out = m.generate({r(st.get('prompt', ''))}, vector=v, layers={r(str(st.get('layers', 'auto')))}, "
                  f"strength={st.get('strength', 1.0)}, max_new_tokens={st.get('max_new_tokens', 60)}, chat={bool(st.get('chat', True))})",
                  "print('original:', out['baseline'])", "print('modified:', out['steered'])"]
    an = exp.get("analysis")
    if an and an.get("prompt"):
        lines += ["", f"a = m.analyze({r(an['prompt'])}, chat={bool(an.get('chat'))})",
                  "print('prediction:', a['prediction'][-1])"]
    pt = exp.get("patching")
    if pt and pt.get("clean"):
        kw = ", ".join(f"{k}={r(pt[k])}" for k in ("corrupted", "wrong", "subject", "mode") if pt.get(k))
        lines += ["", f"p = m.patch({r(pt['clean'])}, {r(pt.get('answer', ''))}{', ' + kw if kw else ''})",
                  "from model_viz import plot_grid", "plot_grid(p)"]
    return "\n".join(lines) + "\n"
