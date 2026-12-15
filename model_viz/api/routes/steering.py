"""Activation steering and weight editing on the loaded model."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from model_viz.api.deps import _steer_model
from model_viz.api.schemas import (
    EditChange,
    EditRequest,
    SaveEdited,
    SteerGenerate,
    SteerLoad,
    SteerVector,
    VectorLoad,
    VectorSave,
)
from model_viz.interpret import steering

router = APIRouter()


def _steer_call(fn, *a):
    try:
        return fn(*a)
    except steering.SteeringError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/api/steer/load")
def steer_load(req: SteerLoad):
    return _steer_model(req.source, load=True).info()


@router.get("/api/steer/status")
def steer_status(source: str):
    m = steering.loaded(source.strip())
    return {"loaded": m is not None, **(m.info() if m else {})}


@router.post("/api/steer/vector")
def steer_vector(req: SteerVector):
    m = _steer_model(req.source, load=False)
    try:
        return m.compute_vector(req.positive, req.negative)
    except steering.SteeringError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/api/steer/edits")
def list_edits(source: str):
    m = steering.loaded(source.strip())
    return {"edits": m.edits if m else [], "ops": steering.EDIT_OPS}


@router.get("/api/steer/target")
def edit_target(source: str, target: str):
    """What a parameter (or module) is: shape, what each dimension means, tied parameters."""
    m = _steer_model(source, load=False)
    return _steer_call(m.target_info, target)


@router.get("/api/steer/targets")
def edit_targets(source: str):
    """Every editable parameter and every module that owns parameters, straight from the loaded model."""
    m = _steer_model(source, load=False)
    return m.targets()


@router.post("/api/steer/edits")
def add_edit(req: EditRequest):
    m = _steer_model(req.source, load=False)
    e = _steer_call(m.add_edit, req.tensor, req.op, req.args)
    return {"edit": e, "edits": m.edits}


@router.post("/api/steer/edits/{eid}")
def change_edit(eid: str, req: EditChange):
    m = _steer_model(req.source, load=False)
    return {"edits": _steer_call(m.set_edit, eid, req.enabled, req.remove)}


@router.post("/api/steer/edits-reset")
def reset_edits(req: SteerLoad):
    m = _steer_model(req.source, load=False)
    m.reset_edits()
    return {"edits": []}


@router.get("/api/steer/vectors")
def list_vectors(source: str):
    m = steering.loaded(source.strip())
    return {"vectors": m.list_vectors() if m else []}


@router.post("/api/steer/vectors/save")
def save_vector(req: VectorSave):
    return _steer_call(_steer_model(req.source, load=False).save_vector, req.vector_id, req.name)


@router.post("/api/steer/vectors/load")
def load_vector(req: VectorLoad):
    return _steer_call(_steer_model(req.source, load=False).load_vector, req.name)


@router.get("/api/steer/edits/saved")
def saved_edits(source: str):
    m = steering.loaded(source.strip())
    return {"edits": m.saved_edits() if m else []}


@router.post("/api/steer/edits/restore")
def restore_edits(req: SteerLoad):
    return {"edits": _steer_call(_steer_model(req.source, load=False).restore_edits)}


@router.post("/api/steer/save")
def save_edited(req: SaveEdited):
    m = _steer_model(req.source, load=False)
    return {"path": _steer_call(m.save_edited, req.name)}


@router.post("/api/steer/generate")
def steer_generate(req: SteerGenerate):
    m = _steer_model(req.source, load=False)
    try:
        return m.generate(req.prompt, req.vector_id, req.layer, req.strength, req.max_new_tokens, req.chat)
    except steering.SteeringError as e:
        raise HTTPException(400, str(e)) from e
