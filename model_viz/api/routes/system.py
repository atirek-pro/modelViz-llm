"""Cache, storage and download status / control."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter

from model_viz.api.deps import _loaded, _lock
from model_viz.api.schemas import CancelDownload
from model_viz.core.cache import cache
from model_viz.core.storage import MODELS_ROOT
from model_viz.formats.stats import BACKEND as STATS_BACKEND

router = APIRouter()


@router.get("/api/cache")
def cache_info():
    return cache.info()


@router.post("/api/cache/clear")
def cache_clear():
    cache.clear()
    with _lock:
        _loaded.clear()
    return cache.info()


@router.get("/api/storage")
def get_storage():
    import shutil
    if Path("/.dockerenv").exists():
        # Docker Desktop reports the Mac's internal disk for shared folders, not the SSD's real size
        return {"models_root": str(MODELS_ROOT), "free_bytes": None, "total_bytes": None,
                "note": "inside Docker: /models is the SSD folder (size not visible here)", "stats_backend": STATS_BACKEND}
    usage = shutil.disk_usage(MODELS_ROOT)
    return {"models_root": str(MODELS_ROOT), "free_bytes": usage.free, "total_bytes": usage.total, "stats_backend": STATS_BACKEND}


@router.get("/api/downloads")
def downloads_active():
    """Running Hub downloads with progress (bytes so far / to fetch)."""
    from model_viz.core import downloads
    return {"downloads": downloads.active()}


@router.post("/api/downloads/cancel")
def downloads_cancel(req: CancelDownload):
    from model_viz.core import downloads
    spec = req.spec.strip()
    hit = downloads.cancel(spec) or any(downloads.cancel(d["spec"]) for d in downloads.active() if d["spec"].split("@")[0] == spec)
    return {"cancelled": bool(hit)}
