"""Tokenizer view and forward-pass analysis (logit lens, attention, MLP neurons)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from model_viz.api.deps import _get, _steer_model
from model_viz.api.schemas import AnalyzeReq, PatchReq, TokenizeReq

router = APIRouter()


def _an(fn, *a):
    from model_viz.interpret import analysis
    try:
        return fn(*a)
    except analysis.AnalysisError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/api/tokenize")
def tokenize_text(req: TokenizeReq):
    from model_viz.interpret import analysis
    item = _get(req.source)
    if item.src.kind not in ("huggingface", "local-safetensors", "local-torch") or not item.src.config:
        raise HTTPException(400, "The tokenizer view needs a Hugging Face-format model (with tokenizer files)")
    try:
        return _an(analysis.tokenize, req.source.strip(), req.text, req.chat)
    except OSError as e:
        raise HTTPException(400, f"No tokenizer found for this model: {e}") from e


@router.post("/api/analyze")
def analyze(req: AnalyzeReq):
    from model_viz.interpret import analysis
    m = _steer_model(req.source, load=False)
    return _an(analysis.analyze, m, req.prompt, req.chat)


@router.get("/api/analyze/neurons")
def analyze_neurons(id: str, layer: int):
    from model_viz.interpret import analysis
    return _an(analysis.neurons, id, layer)


@router.get("/api/analyze/attention")
def analyze_attention(id: str, layer: int):
    from model_viz.interpret import analysis
    return _an(analysis.attention, id, layer)


@router.get("/api/analyze/routing")
def analyze_routing(id: str, layer: int):
    from model_viz.interpret import analysis
    return _an(analysis.routing, id, layer)


@router.post("/api/patch")
def activation_patching(req: PatchReq):
    """Activation patching / causal tracing on the loaded model (see interpret/patching.py)."""
    from model_viz.interpret import patching
    m = _steer_model(req.source, load=False)
    try:
        return patching.run(m, req.clean, req.answer, req.corrupted or None, req.wrong or None, req.subject or None,
                            req.mode, req.chat, req.noise)
    except patching.PatchError as e:
        raise HTTPException(400, str(e)) from e
