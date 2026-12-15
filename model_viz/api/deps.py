"""Shared request handling for the routers: storage is configured first, then the engine (core/registry.py)
is wrapped so its errors become HTTP responses."""

from __future__ import annotations

from model_viz.core.storage import configure_storage

configure_storage(required=True)    # point HF / Kaggle / torch caches at the SSD before model libraries load

from fastapi import HTTPException  # noqa: E402

from model_viz.core import registry  # noqa: E402
from model_viz.core.registry import (  # noqa: E402,F401  (re-exported for the routers)
    _TF_VERSION,
    MAX_TENSOR_BYTES,
    PREVIEW_BYTES,
    REMOTE_CODE_ENABLED,
    _inflight,
    _loaded,
    _lock,
    _remote_allow,
)


def _http(fn):
    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except registry.EngineError as e:
            raise HTTPException(e.status, str(e)) from e
    wrapped.__name__ = fn.__name__
    return wrapped


_get = _http(registry.open_model)
_steer_model = _http(registry.steering_model)
tensor_stats = _http(registry.tensor_stats)
model_graph = _http(registry.model_graph)
enable_remote_code = _http(registry.enable_remote_code)


# ---------------------------------------------------------------------------
# File browser for opening local models ("Open from disk…")
# ---------------------------------------------------------------------------
_WEIGHT_SUFFIX = {".safetensors": "safetensors", ".bin": "PyTorch", ".pt": "PyTorch", ".pth": "PyTorch",
                  ".pt2": "torch.export", ".onnx": "ONNX", ".gguf": "GGUF"}
