"""Whole-model operations: compare, LoRA merge, blend, GGUF export and test run."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from model_viz.api.schemas import BlendReq, DiffReq, GgufReq, GgufRunReq, MergeReq
from model_viz.core.storage import MODELS_ROOT
from model_viz.ops import model_ops

router = APIRouter()


def _ops(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except model_ops.OpsError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/api/ops/info")
def ops_info():
    import shutil as _sh
    return {"backend": model_ops.BACKEND, "methods": model_ops.METHODS,
            "quants": list(model_ops.CONVERTER_TYPES) + (list(model_ops.LLAMA_QUANTS) if _sh.which("llama-quantize") else []),
            "converter": str(model_ops.llama_converter() or "") or None,
            "llama_cpp": bool(_sh.which("llama-completion") or _sh.which("llama-simple")),
            "merged_root": str(model_ops.MERGED_ROOT), "gguf_root": str(model_ops.GGUF_ROOT)}


@router.get("/api/ops/recent")
def ops_recent():
    """Models this app produced on the SSD, newest first (for pickers in the UI)."""
    root = MODELS_ROOT
    out = []
    for pattern, kind in (("tuning/*/checkpoints/final", "tuned"), ("edited/*", "edited"), ("merged/*", "merged")):
        for d in root.glob(pattern):
            if (d / "config.json").exists():
                out.append({"path": str(d), "kind": kind, "name": d.parent.parent.name if kind == "tuned" else d.name,
                            "adapter": str(d / "adapter") if (d / "adapter" / "adapter_config.json").exists() else None,
                            "mtime": d.stat().st_mtime})
    ggufs = [{"path": str(f), "kind": "gguf", "name": f.name, "size": f.stat().st_size, "mtime": f.stat().st_mtime}
             for f in (root / "gguf").glob("*.gguf")] if (root / "gguf").exists() else []
    key = lambda x: -x["mtime"]  # noqa: E731
    return {"models": sorted(out, key=key)[:60], "gguf": sorted(ggufs, key=key)[:30]}


@router.post("/api/ops/diff")
def ops_diff(req: DiffReq):
    return model_ops.start_task("diff", model_ops.diff_models, spec_a=req.a, spec_b=req.b)


@router.get("/api/ops/diff_tensor")
def ops_diff_tensor(a: str, b: str, name: str, name_b: str | None = None):
    return _ops(model_ops.diff_tensor, a, b, name, name_b)


@router.post("/api/ops/merge_lora")
def ops_merge(req: MergeReq):
    return model_ops.start_task("merge_lora", model_ops.merge_lora, base_spec=req.base, adapter_dir=req.adapter)


@router.post("/api/ops/blend")
def ops_blend(req: BlendReq):
    return model_ops.start_task("blend", model_ops.blend_models, specs=req.models, method=req.method, weights=req.weights,
                                base_spec=req.base, density=req.density, t=req.t, out_dtype=req.out_dtype, label=req.label)


@router.post("/api/ops/gguf")
def ops_gguf(req: GgufReq):
    return model_ops.start_task("gguf", model_ops.export_gguf, spec=req.source, quant=req.quant, label=req.label)


@router.post("/api/ops/gguf_run")
def ops_gguf_run(req: GgufRunReq):
    return _ops(model_ops.run_gguf, req.path, req.prompt, req.n_tokens, req.source_dir)


@router.get("/api/ops/tasks/{tid}")
def ops_task(tid: str):
    return _ops(model_ops.get_task, tid)


@router.post("/api/ops/llama_converter")
def get_llama_converter():
    """Fetch llama.cpp's converter from its official repository (pinned to the installed llama.cpp build)."""
    return _ops(model_ops.fetch_llama_converter)
