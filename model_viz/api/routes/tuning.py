"""Fine-tuning jobs: datasets, jobs, cancel, base-vs-tuned comparison."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from model_viz.api.deps import _get
from model_viz.api.schemas import ArchiveReq, CompareRequest, DatasetQuery, DatasetUpload, JobRequest
from model_viz.training import tuning

router = APIRouter()


def _tuning_call(fn, *a):
    try:
        return fn(*a)
    except tuning.TuningError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/api/tuning/info")
def tuning_info():
    from model_viz.core import hardware
    hw = hardware.info()
    return {"device": hw["device"], "device_name": hw["name"], "memory_gb": round(hw["memory_bytes"] / 2**30, 1),
            "qlora": {"available": True, "backend": tuning.qlora_backend()},
            "max_params": {**{k: hardware.max_params(k) for k in ("full", "lora", "inference")},
                           "qlora": hardware.max_params("qlora" if tuning.qlora_backend() == "bitsandbytes" else "qlora_builtin")},
            "full_ft_max_params": hardware.max_params("full"), "output_root": str(tuning.TUNING_ROOT)}


@router.post("/api/tuning/datasets")
def upload_dataset(req: DatasetUpload):
    return _tuning_call(tuning.save_dataset, req.name, req.content)


@router.post("/api/tuning/jobs")
def create_tuning_job(req: JobRequest):
    item = _get(req.base_model)
    if item.src.kind not in ("huggingface", "local-safetensors") or not item.src.config:
        raise HTTPException(400, "Tuning needs a Hugging Face-format base model (hub repo, or a local folder with config.json + safetensors)")
    teacher_params = None
    if req.task == "distill" and req.teacher_model:
        t = _get(req.teacher_model)
        if t.src.kind not in ("huggingface", "local-safetensors") or not t.src.config:
            raise HTTPException(400, "The teacher must be a Hugging Face-format model (hub repo or local folder with config.json)")
        teacher_params = t.summary["total_params"]
    cfg = tuning.TuningConfig(**req.model_dump())
    return _tuning_call(tuning.create_job, cfg, item.summary["total_params"], teacher_params).public()


@router.get("/api/tuning/jobs")
def list_tuning_jobs(archived: bool = False):
    return tuning.list_jobs(archived)


@router.post("/api/tuning/jobs/{jid}/archive")
def archive_tuning_job(jid: str, req: ArchiveReq):
    return _tuning_call(tuning.archive_job, jid, req.archived).public()


@router.get("/api/tuning/jobs/{jid}/size")
def tuning_job_size(jid: str):
    return {"bytes": _tuning_call(tuning.job_disk_bytes, jid)}


@router.delete("/api/tuning/jobs/{jid}")
def delete_tuning_job(jid: str):
    """Remove a finished job and its files (checkpoints, final model) from the SSD."""
    return _tuning_call(tuning.delete_job, jid)


@router.get("/api/tuning/datasets/{did}/explore")
def explore_dataset(did: str, max_seq_len: int = 1024):
    """Schemas, a summary and ready-made SQL queries for a dataset (DuckDB)."""
    from model_viz.training import dataset_sql
    try:
        return _tuning_call(dataset_sql.explore, did, max_seq_len)
    except dataset_sql.DatasetSQLError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/api/tuning/datasets/{did}/query")
def query_dataset(did: str, req: DatasetQuery):
    from model_viz.training import dataset_sql
    try:
        return _tuning_call(dataset_sql.query, did, req.sql)
    except dataset_sql.DatasetSQLError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/api/tuning/jobs/{jid}")
def get_tuning_job(jid: str):
    return _tuning_call(tuning.get_job, jid).public()


@router.post("/api/tuning/jobs/{jid}/cancel")
def cancel_tuning_job(jid: str):
    return _tuning_call(tuning.cancel_job, jid).public()


@router.post("/api/tuning/jobs/{jid}/compare")
def compare_tuning_job(jid: str, req: CompareRequest):
    return _tuning_call(tuning.compare, jid, req.prompt, req.max_new_tokens)
