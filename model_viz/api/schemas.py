"""Request bodies (pydantic models) for the API."""

from __future__ import annotations

from pydantic import BaseModel


class RemoteCodeOptIn(BaseModel):
    source: str


# ---------------------------------------------------------------------------
# Activation steering (runs the real weights; downloads go to the external SSD)
# ---------------------------------------------------------------------------
class SteerLoad(BaseModel):
    source: str


class SteerVector(BaseModel):
    source: str
    positive: list[str]
    negative: list[str]


class SteerGenerate(BaseModel):
    source: str
    vector_id: str | None = None
    prompt: str
    layer: int | str = 0                  # one layer, or several: "6-8", "4,6,8"
    strength: float = 1.0
    max_new_tokens: int = 60
    chat: bool = True


class CancelDownload(BaseModel):
    spec: str


class TokenizeReq(BaseModel):
    source: str
    text: str
    chat: bool = False


class AnalyzeReq(BaseModel):
    source: str
    prompt: str
    chat: bool = True


class PatchReq(BaseModel):
    source: str
    clean: str
    answer: str
    corrupted: str | None = None
    wrong: str | None = None
    subject: str | None = None
    mode: str = "residual"           # residual | sublayers | heads
    chat: bool = False
    noise: float = 3.0


class EditRequest(BaseModel):
    source: str
    tensor: str
    op: str
    args: dict = {}


class EditChange(BaseModel):
    source: str
    enabled: bool | None = None
    remove: bool = False


class SaveEdited(BaseModel):
    source: str
    name: str = "edited"


class VectorSave(BaseModel):
    source: str
    vector_id: str
    name: str


class VectorLoad(BaseModel):
    source: str
    name: str


# ---------------------------------------------------------------------------
# Tuning (local "managed tuning": SFT with full / LoRA / QLoRA, outputs on the SSD)
# ---------------------------------------------------------------------------
class DatasetUpload(BaseModel):
    name: str
    content: str


class JobRequest(BaseModel):
    base_model: str
    train_dataset: str
    validation_dataset: str | None = None
    method: str = "lora"
    epochs: int = 3
    learning_rate: float | None = None
    batch_size: int = 4
    grad_accum: int = 1
    max_seq_len: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"
    task: str = "sft"
    teacher_model: str | None = None
    distill_mode: str = "sequence"
    temperature: float = 2.0
    kd_alpha: float = 0.5
    teacher_max_new_tokens: int = 256
    dpo_beta: float = 0.1
    resume_from: str | None = None
    warmup_ratio: float = 0.03
    seed: int = 42
    weight_decay: float = 0.0
    lr_scheduler: str = "cosine"
    max_grad_norm: float = 1.0
    max_steps: int = 0
    gradient_checkpointing: str = "auto"
    train_on_prompt: bool = False
    neftune_alpha: float = 0.0
    use_rslora: bool = False
    use_dora: bool = False
    modules_to_save: str = ""
    packing: bool = False
    optimizer: str = "adamw"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    eval_steps: int = 0
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    load_best_at_end: bool = False
    qlora_quant_type: str = "nf4"
    qlora_double_quant: bool = True
    qlora_compute_dtype: str = "auto"


class CompareRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 80


class DiffReq(BaseModel):
    a: str
    b: str


class MergeReq(BaseModel):
    base: str
    adapter: str


class BlendReq(BaseModel):
    models: list[str]
    method: str = "linear"
    weights: list[float] | None = None
    base: str | None = None
    density: float = 0.2
    t: float = 0.5
    out_dtype: str = "BF16"
    label: str = "blend"


class GgufReq(BaseModel):
    source: str
    quant: str = "Q8_0"
    label: str | None = None


class GgufRunReq(BaseModel):
    path: str
    prompt: str
    n_tokens: int = 40
    source_dir: str | None = None


class ExperimentBody(BaseModel):
    experiment: dict
    capture: bool = False


class ArchiveReq(BaseModel):
    archived: bool = True


class DatasetQuery(BaseModel):
    sql: str
