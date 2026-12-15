"""The engine behind both the web API and the Python API: opening models (cached per exact version),
rebuilding / tracing their architecture, tensor statistics, data-flow graphs, and access to the loaded
(steering) model. No HTTP here: problems raise EngineError, whose `status` the web API turns into a response."""

from __future__ import annotations

import os
import threading

from model_viz.architecture.graph_sources import (
    ExportedProgramArch,
    OnnxArch,
)
from model_viz.architecture.hf_arch import ArchInfo
from model_viz.architecture.tree import build_tree, summarize
from model_viz.core.cache import cache
from model_viz.formats.loaders import ModelSource, open_source
from model_viz.formats.stats import source_stats
from model_viz.interpret import steering


class EngineError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# architecture support depends on the installed transformers: an upgrade must not serve old trees / graphs
try:
    from importlib.metadata import version as _pkg_version
    _TF_VERSION = _pkg_version("transformers")
except Exception:
    _TF_VERSION = "none"


# Max bytes read per tensor; bigger tensors are sampled by leading rows.
MAX_TENSOR_BYTES = int(os.environ.get("MODEL_VIZ_MAX_TENSOR_MB", "128")) * 1024 * 1024


# ---------------------------------------------------------------------------
# Custom model code (trust_remote_code): off unless the server allows it
# (MODEL_VIZ_ALLOW_REMOTE_CODE=1, set by docker-compose) AND the user opted in
# for that repo. The opt-in pins the exact commit the user saw.
# ---------------------------------------------------------------------------
REMOTE_CODE_ENABLED = os.environ.get("MODEL_VIZ_ALLOW_REMOTE_CODE") == "1"


_remote_allow: dict[str, str] = {}     # repo_id -> pinned commit sha


def remote_code_ok(src: ModelSource):
    repo = getattr(src, "repo_id", None)
    if REMOTE_CODE_ENABLED and repo in _remote_allow:
        return repo, _remote_allow[repo]
    return None


def arch_for(src: ModelSource):
    """Pick how to get a data-flow graph (and module classes) for this checkpoint."""
    if src.kind.endswith("coreml"):
        from model_viz.architecture.graph_sources import CoreMLArch
        return CoreMLArch(src)
    if src.kind == "local-pt2":
        return ExportedProgramArch(src.ep)
    if src.kind == "local-onnx" and not src.config:
        return OnnxArch(src.model)
    chosen = _arch_from.get(src.label)
    if chosen:
        # the user chose which model's architecture this checkpoint has (weights-only formats: Orbax / JAX,
        # bare .pt, GGUF without origin, …); names that match link the graph to the tree
        cfg, where = chosen
        arch = ArchInfo(cfg, processor_source=where)
        arch.inferred_note = f"Architecture of {where} (chosen for this checkpoint)."
        return arch
    if src.config and src.config.get("model_type") or (src.config or {}).get("architecture") or (src.config or {}).get("auto_map"):
        # where the model's own processor lives (used to build real dummy image inputs for tracing)
        proc = getattr(src, "processor_repo", None) or getattr(src, "repo_id", None) or \
            (str(src.root) if src.kind == "local-safetensors" else None)
        return ArchInfo(src.config, allow_remote_code=remote_code_ok(src), processor_source=proc)
    if src.config:
        return ArchInfo(src.config)          # explains why there's no architecture (e.g. an unmapped GGUF)
    return None


_arch_from: dict[str, tuple[dict, str]] = {}     # checkpoint spec -> (config, where it came from)


def set_architecture_from(source: str, from_spec: str) -> dict:
    """Use another model's config.json as this checkpoint's architecture (a Hugging Face repo or a local folder)."""
    import json
    from pathlib import Path
    from_spec = (from_spec or "").strip()
    if not from_spec:
        _arch_from.pop(source.strip(), None)
    else:
        p = Path(from_spec).expanduser()
        try:
            if p.exists():
                cfg = json.loads((p / "config.json" if p.is_dir() else p).read_text())
            else:
                from huggingface_hub import hf_hub_download
                cfg = json.loads(Path(hf_hub_download(from_spec, "config.json")).read_text())
        except Exception as e:
            raise EngineError(f"couldn't read a config.json from {from_spec}: {type(e).__name__}: {e}") from e
        _arch_from[source.strip()] = (cfg, from_spec)
    with _lock:
        _loaded.pop(source.strip(), None)
    item = open_model(source)
    return {"architecture": item.summary["arch"], "from": from_spec or None}


class Loaded:
    """One opened model. The layer tree + summary come from the cache when this exact
    model version was opened before; the rebuilt architecture is only created when a
    feature needs it (data flow, steering, tuning)."""

    def __init__(self, src: ModelSource):
        self.src = src
        self._arch = None
        self._arch_done = False
        # the custom-code opt-in changes what the summary says about data flow, so it's part of the key
        chosen = _arch_from.get(src.label)
        self._key = (f"model:{src.fingerprint}:rc={remote_code_ok(src)}:tf={_TF_VERSION}:from={chosen[1] if chosen else ''}"
                     if src.fingerprint else None)
        hit = cache.get_json(self._key) if self._key else None
        if hit:
            self.tree, self.summary = hit["tree"], hit["summary"]
            self.summary["cached"] = True
            return
        self.tree = build_tree(src.tensors, self.arch, src.config, getattr(src, "st_pipeline", None))
        self.summary = summarize(src, self.arch)
        if self._key:
            cache.set_json(self._key, {"tree": self.tree, "summary": self.summary})

    @property
    def arch(self):
        if not self._arch_done:
            self._arch_done = True
            self._arch = arch_for(self.src)
            if self._arch and self._arch.ok:
                self._arch.align(list(self.src.tensors))
        return self._arch


_loaded: dict[str, Loaded] = {}


_lock = threading.Lock()


def open_model(spec: str) -> Loaded:
    spec = spec.strip()
    if not spec:
        raise EngineError("Enter a Hugging Face repo id or a local path")
    with _lock:
        item = _loaded.get(spec)
        if item is not None and not item.src.is_stale():
            return item
        _loaded.pop(spec, None)          # local files changed on disk: reopen (new fingerprint)
    try:
        item = Loaded(open_source(spec))
    except Exception as e:  # surface loader errors to the UI as readable messages
        raise EngineError(f"{type(e).__name__}: {e}") from e
    with _lock:
        _loaded[spec] = item
    return item


# Over the network, a first look reads only the leading rows of big tensors (seconds, not minutes);
# "Load all rows" asks for up to MAX_TENSOR_BYTES. Local files are always read in full.
PREVIEW_BYTES = int(float(os.environ.get("MODEL_VIZ_PREVIEW_MB", "8")) * 1024 * 1024)


_inflight: dict = {}           # key -> threading.Event (identical concurrent requests share one download)


def steering_model(source: str, load: bool) -> steering.SteeringModel:
    item = open_model(source)
    if item.src.kind not in ("huggingface", "local-safetensors") or not item.src.config:
        raise EngineError("Steering needs a Hugging Face-format model (hub repo, or a local folder "
                                 "with config.json + safetensors). JAX/Orbax and bare .pt checkpoints can't be run here.")
    m = steering.loaded(source.strip())
    if m is None and load:
        try:
            m = steering.get_model(source.strip(), item.summary["total_params"], remote_code_ok(item.src))
        except steering.SteeringError as e:
            raise EngineError(str(e)) from e
        except Exception as e:
            raise EngineError(f"Could not load the model: {type(e).__name__}: {e}") from e
    if m is None:
        raise EngineError("Load the model for steering first", 409)
    return m


def tensor_stats(source: str, name: str, full: bool = False) -> dict:
    src = open_model(source).src
    if name not in src.tensors:
        raise EngineError(f"No tensor named {name}", 404)
    remote = src.kind.startswith("huggingface")
    limit = MAX_TENSOR_BYTES if (full or not remote) else PREVIEW_BYTES
    key = f"stats:{src.fingerprint}:{name}:{limit}" if src.fingerprint else None
    hit = cache.get_json(key) if key else None
    if hit:
        return hit
    if key:                                   # single-flight: a second click waits for the first download
        with _lock:
            ev = _inflight.get(key)
            mine = ev is None
            if mine:
                ev = _inflight[key] = threading.Event()
        if not mine:
            ev.wait(timeout=900)
            hit = cache.get_json(key)
            if hit:
                return hit
    try:
        try:
            stats = source_stats(src, name, limit)
        except Exception as e:
            raise EngineError(f"Could not load {name}: {type(e).__name__}: {e}") from e
        meta = src.tensors[name]
        stats.update(name=name, dtype=meta.dtype, remote=remote, total_bytes=meta.nbytes,
                     can_load_more=bool(remote and stats.get("sampled") and limit < MAX_TENSOR_BYTES))
        if key:
            cache.set_json(key, stats)
        return stats
    finally:
        if key:
            with _lock:
                ev = _inflight.pop(key, None)
            if ev:
                ev.set()


def append_st_pipeline(g: dict, pipeline: list) -> dict:
    """Continue the traced transformer graph through the sentence-transformers stages."""
    g = {**g, "nodes": list(g["nodes"]), "edges": list(g["edges"])}
    for n in g["nodes"]:
        if n["id"] == "out":
            n["label"] = "token vectors"
    prev = "out"
    for i, st in enumerate(pipeline):
        c = st["config"]
        detail = ""
        if st["type"] == "Pooling":
            detail = ", ".join(k.removeprefix("pooling_mode_").removesuffix("_tokens") for k, v in c.items() if k.startswith("pooling_mode_") and v)
        elif st["type"] == "Dense":
            detail = f"{c.get('in_features')} → {c.get('out_features')}"
        nid = f"st:{i}"
        g["nodes"].append({"id": nid, "type": "module", "label": st["name"], "module": st["name"],
                           "cls": f"{st['type']} {detail}".strip(), "shape": None, "tree_path": st["name"]})
        g["edges"].append([prev, nid])
        prev = nid
    g["nodes"].append({"id": "st:emb", "type": "io", "label": "sentence embedding", "module": "", "shape": None, "tree_path": None})
    g["edges"].append([prev, "st:emb"])
    g["note"] = ((g.get("note") or "") + " Sentence-embedding stages from modules.json appended after the transformer.").strip()
    return g


def model_graph(source: str) -> dict:
    """Traced data-flow graph (torch.export on a weightless copy of the model)."""
    item = open_model(source)
    chosen = _arch_from.get(item.src.label)
    key = (f"graph:{item.src.fingerprint}:tf={_TF_VERSION}:from={chosen[1] if chosen else ''}"
           if item.src.fingerprint else None)
    cached = cache.get_json(key) if key else None
    if cached:                           # before touching item.arch, which rebuilds the model
        return cached
    if not item.arch or not item.arch.ok:
        reason = item.arch.error if item.arch else "this checkpoint has no config.json and its architecture couldn't be inferred"
        return {"error": f"No data-flow graph: {reason}"}
    g = dict(item.arch.graph())
    note = " ".join(n for n in (getattr(item.src, "inferred_note", None), getattr(item.arch, "inferred_note", None)) if n) or None
    if note and "error" not in g:
        g["note"] = note + (" " + g["note"] if g.get("note") else "")
    if "error" not in g and getattr(item.src, "st_pipeline", None):
        g = append_st_pipeline(g, item.src.st_pipeline)
    if key and "error" not in g:
        cache.set_json(key, g)
    return g


def enable_remote_code(source: str) -> dict:
    """Opt in to running this Hugging Face repo's own modelling code, pinned to its current commit."""
    if not REMOTE_CODE_ENABLED:
        raise EngineError("Custom model code is disabled. It is only allowed when the app runs in Docker "
                          "(MODEL_VIZ_ALLOW_REMOTE_CODE=1), so the code is isolated in the container.", 403)
    item = open_model(source)
    repo = getattr(item.src, "repo_id", None)
    if not repo:
        raise EngineError("Custom model code can only be enabled for Hugging Face hub repos")
    from huggingface_hub import HfApi
    sha = HfApi().model_info(repo, revision=getattr(item.src, "revision", None)).sha
    _remote_allow[repo] = sha
    with _lock:                      # rebuild with the code enabled
        _loaded.pop(source.strip(), None)
    open_model(source)
    return {"repo": repo, "commit": sha}
