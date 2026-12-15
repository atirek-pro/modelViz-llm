"""Opening models and reading them: layer tree, data-flow graph, tensors, the file browser, Hub search, custom-code opt-in."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from model_viz.api.deps import (
    _WEIGHT_SUFFIX,
    REMOTE_CODE_ENABLED,
    _get,
    _remote_allow,
    enable_remote_code,
    model_graph,
    tensor_stats,
)
from model_viz.api.schemas import RemoteCodeOptIn
from model_viz.architecture.hf_arch import has_model_code
from model_viz.core.cache import cache
from model_viz.core.storage import MODELS_ROOT

router = APIRouter()


def _loadable(p: Path) -> str | None:
    """What kind of model this file / folder is, or None."""
    try:
        if p.is_file():
            return _WEIGHT_SUFFIX.get(p.suffix.lower())
        if (p / "_METADATA").exists() or (p / "_CHECKPOINT_METADATA").exists():
            return "Orbax (JAX)"
        kinds = {_WEIGHT_SUFFIX[f.suffix.lower()] for f in p.iterdir() if f.suffix.lower() in _WEIGHT_SUFFIX}
        if kinds:
            return " + ".join(sorted(kinds)) + (" + config" if (p / "config.json").exists() else "")
    except (PermissionError, OSError):
        return None
    return None


def _fs_roots() -> list[dict]:
    roots = [{"name": "Models on SSD", "path": str(MODELS_ROOT)}]
    if Path("/ssd").exists():                       # inside Docker
        roots.append({"name": "SSD (/ssd)", "path": "/ssd"})
    else:
        roots.append({"name": "Home", "path": str(Path.home())})
        vols = Path("/Volumes")
        if vols.exists():
            for v in sorted(vols.iterdir()):
                if v.is_dir() and not v.is_symlink() and v.name not in ("Recovery",):
                    roots.append({"name": v.name, "path": str(v)})
    hf = Path(os.environ.get("HF_HUB_CACHE", ""))
    if hf.exists():
        roots.append({"name": "Hugging Face cache", "path": str(hf)})
    return roots


@router.get("/api/model")
def get_model(source: str):
    item = _get(source)
    cfg = item.src.config or {}
    summary = dict(item.summary)
    summary["remote_code"] = {
        "needed": has_model_code(cfg) and not (item.arch and item.arch.ok),
        "server_allows": REMOTE_CODE_ENABLED,
        "pinned": _remote_allow.get(getattr(item.src, "repo_id", None)),
    }
    return {"summary": summary, "tree": item.tree}


@router.post("/api/remote_code")
def enable_remote_code_route(req: RemoteCodeOptIn):
    """Opt in to running this Hugging Face repo's own modelling code, pinned to its current commit."""
    return enable_remote_code(req.source)


@router.get("/api/graph")
def get_graph(source: str):
    """Traced data-flow graph (torch.export on a weightless copy of the model)."""
    return model_graph(source)


@router.get("/api/tensor")
def get_tensor(source: str, name: str, full: bool = False):
    return tensor_stats(source.strip(), name, full)


@router.get("/api/fs/list")
def fs_list(path: str | None = None):
    p = Path(path).expanduser() if path else Path(_fs_roots()[0]["path"])
    try:
        p = p.resolve()
        if not p.exists():
            raise HTTPException(404, f"{p} doesn't exist")
        if p.is_file():
            p = p.parent
        entries = []
        for child in sorted(p.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower())):
            if child.name.startswith("."):
                continue
            is_dir = child.is_dir()
            if not is_dir and child.suffix.lower() not in _WEIGHT_SUFFIX:
                continue                              # only folders and weight files
            entries.append({"name": child.name, "path": str(child), "is_dir": is_dir,
                            "loadable": _loadable(child),
                            "size": None if is_dir else child.stat().st_size})
            if len(entries) >= 1000:
                break
    except PermissionError as e:
        raise HTTPException(403, f"No permission to read {p}") from e
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None,
            "loadable": _loadable(p), "entries": entries, "roots": _fs_roots()}


@router.get("/api/hub/search")
def hub_search(q: str, limit: int = 15):
    """Search Hugging Face models (results cached for an hour)."""
    q = q.strip()
    if len(q) < 2:
        return {"models": []}
    limit = max(1, min(int(limit), 40))

    def fetch():
        from huggingface_hub import HfApi
        out = []
        # 'gated' is only returned when asked for explicitly
        for m in HfApi().list_models(search=q, sort="downloads", limit=limit,
                                     expand=["downloads", "likes", "pipeline_tag", "gated"]):
            out.append({"id": m.id, "downloads": getattr(m, "downloads", None), "likes": getattr(m, "likes", None),
                        "task": getattr(m, "pipeline_tag", None), "gated": bool(getattr(m, "gated", False))})
        return {"models": out}
    try:
        return cache.cached(f"hub2:{limit}:{q.lower()}", fetch, ttl=3600)
    except Exception as e:
        raise HTTPException(502, f"Hugging Face search failed: {type(e).__name__}: {e}") from e


class ArchitectureFrom(BaseModel):
    source: str
    from_model: str = ""


@router.post("/api/architecture_from")
def architecture_from(req: ArchitectureFrom):
    """Use another model's architecture (its config.json) for a checkpoint whose own can't be determined."""
    from model_viz.core import registry
    try:
        return registry.set_architecture_from(req.source, req.from_model)
    except registry.EngineError as e:
        raise HTTPException(e.status, str(e)) from e
