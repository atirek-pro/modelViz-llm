"""Saving, loading, applying and sharing experiments (interpret/experiments.py)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from model_viz.api.schemas import ExperimentBody
from model_viz.core import registry
from model_viz.interpret import experiments, steering

router = APIRouter()


def _call(fn, *a):
    try:
        return fn(*a)
    except (experiments.ExperimentError, steering.SteeringError) as e:
        raise HTTPException(400, str(e)) from e
    except registry.EngineError as e:
        raise HTTPException(e.status, str(e)) from e


@router.get("/api/experiments")
def list_experiments():
    return {"experiments": experiments.listing()}


@router.get("/api/experiments/{name}")
def get_experiment(name: str):
    return _call(experiments.get, name)


@router.delete("/api/experiments/{name}")
def delete_experiment(name: str):
    return {"deleted": experiments.delete(name)}


@router.post("/api/experiments")
def save_experiment(req: ExperimentBody):
    """Save; with capture=true the server adds the exact model commit and the loaded model's edits."""
    exp = _call(experiments.validate, req.experiment)
    if req.capture:
        exp = experiments.capture(exp)
    return {**_call(experiments.save, exp), "experiment": exp}


@router.post("/api/experiments/apply")
def apply_experiment(req: ExperimentBody):
    return _call(experiments.apply, req.experiment)


@router.post("/api/experiments/python")
def experiment_python(req: ExperimentBody):
    return {"code": _call(experiments.to_python, req.experiment)}
