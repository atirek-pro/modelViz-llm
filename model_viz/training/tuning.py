"""Local "managed tuning" for any Hugging Face causal LM, modelled on Google's
open-model tuning (Vertex AI / Gemini Enterprise Agent Platform):

  * dataset formats: prompt/completion, chat `messages`, GenerateContent
    (`systemInstruction` + `contents[].parts[]`), one JSON object per line
  * tuning modes: full fine-tuning, LoRA (PEFT adapter), QLoRA (4-bit base + LoRA:
    bitsandbytes on NVIDIA GPUs, the built-in NF4 implementation in nf4.py everywhere else)
  * runs on NVIDIA GPUs (CUDA, bf16), Apple Silicon (MPS) or CPU; memory limits come
    from the hardware actually present (hardware.py)
  * distillation (teacher -> student), two ways:
      - sequence-level (as Google does): the teacher writes answers for the prompts
        (the training file may contain prompts only), then the student is fine-tuned
        on them; works between any two models. Saved as distillation_labelled_dataset.jsonl
      - logit matching: the student is trained to match the teacher's full next-token
        distribution (KL divergence at temperature T, mixed with the usual loss);
        needs the same tokenizer for both models
  * outputs, on the external SSD, laid out like Google's:
        <MODELS_ROOT>/tuning/<job>/checkpoints/checkpoint-<step>/   (one per epoch, max 10 kept)
        <MODELS_ROOT>/tuning/<job>/checkpoints/final/               (merged, loadable model)
        <MODELS_ROOT>/tuning/<job>/checkpoints/final/adapter/       (LoRA adapter only)
  * loss is computed on the response tokens only (prompt / user turns are masked)
  * preference tuning (DPO): {"prompt", "chosen", "rejected"} records; LoRA / QLoRA only, the
    reference model is the base itself (adapters switched off), so no second copy is loaded
  * evaluation: validation perplexity before vs after, and side-by-side answers
    (reference / base / tuned) for a few prompts
  * resume: start from any earlier job's checkpoint

Runs on the Apple-Silicon GPU (MPS) when available. One job at a time; it
shares the single model slot with steering (16 GB machine).
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import re
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from model_viz.core import hardware
from model_viz.core.storage import MODELS_ROOT

TUNING_ROOT = MODELS_ROOT / "tuning"
DATASET_ROOT = MODELS_ROOT / "datasets"
MAX_DATASET_BYTES = 100 * 1024 * 1024
MAX_KEPT_CHECKPOINTS = 10
# Memory limits are computed from the actual GPU / RAM size: see hardware.max_params().


class TuningError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def _to_messages(rec: dict) -> list[dict]:
    """Normalise one record (any of the three formats) to chat messages."""
    if "prompt" in rec:
        if not isinstance(rec["prompt"], str) or not isinstance(rec.get("completion", ""), str):
            raise TuningError("`prompt` and `completion` must be strings")
        msgs = [{"role": "user", "content": rec["prompt"]}]
        if rec.get("completion"):
            msgs.append({"role": "assistant", "content": rec["completion"]})
        return msgs
    if "messages" in rec:
        msgs = rec["messages"]
        if not isinstance(msgs, list) or not msgs:
            raise TuningError("`messages` must be a non-empty list")
        out = []
        for m in msgs:
            role, content = m.get("role"), m.get("content")
            if role not in ("system", "user", "assistant"):
                raise TuningError(f"unknown role {role!r} (use system / user / assistant)")
            if isinstance(content, list):     # multimodal parts
                if any(p.get("type") != "text" for p in content):
                    raise TuningError("image parts aren't supported: text-only datasets")
                content = "".join(p.get("text", "") for p in content)
            if not isinstance(content, str):
                raise TuningError("message `content` must be a string")
            out.append({"role": role, "content": content})
        return out
    if "contents" in rec:
        out = []
        sys_inst = rec.get("systemInstruction")
        if sys_inst:
            out.append({"role": "system", "content": "".join(p.get("text", "") for p in sys_inst.get("parts", []))})
        for c in rec["contents"]:
            role = {"model": "assistant"}.get(c.get("role"), c.get("role"))
            if role not in ("user", "assistant"):
                raise TuningError(f"unknown role {c.get('role')!r} in `contents`")
            parts = c.get("parts", [])
            if any("text" not in p for p in parts):
                raise TuningError("only text parts are supported (no file_data / images)")
            out.append({"role": role, "content": "".join(p["text"] for p in parts)})
        return out
    raise TuningError("unrecognised record: expected prompt/completion, messages, or contents")


def has_answer(msgs) -> bool:
    if isinstance(msgs, dict):          # preference example: chosen / rejected are its answers
        return True
    return any(m["role"] == "assistant" and m["content"].strip() for m in msgs)


def _preference(rec: dict) -> dict:
    chosen, rejected = rec.get("chosen"), rec.get("rejected")
    if not isinstance(chosen, str) or not isinstance(rejected, str) or not chosen.strip() or not rejected.strip():
        raise TuningError("`chosen` and `rejected` must be non-empty strings")
    msgs = _to_messages({k: v for k, v in rec.items() if k not in ("chosen", "rejected")})
    if msgs[-1]["role"] != "user":
        raise TuningError("the prompt of a preference example must end with a user turn")
    return {"prompt": msgs, "chosen": chosen, "rejected": rejected}


def validate_dataset(text: str, allow_prompt_only: bool = True) -> dict:
    """Parse and check a JSONL dataset. Returns counts, detected format(s) and per-line errors.
    Prompt-only examples (no completion / assistant turn) are kept: distillation's teacher answers them."""
    examples, errors, formats = [], [], set()
    for i, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise TuningError("each line must be a JSON object")
            if "chosen" in rec or "rejected" in rec:
                examples.append(_preference(rec))
                formats.add("preference")
                continue
            msgs = _to_messages(rec)
            if not has_answer(msgs):
                if not allow_prompt_only:
                    raise TuningError("no assistant / completion text to learn from")
                if msgs[-1]["role"] != "user":
                    raise TuningError("prompt-only examples must end with a user turn")
            formats.add("prompt-completion" if "prompt" in rec else "messages" if "messages" in rec else "contents")
            examples.append(msgs)
        except json.JSONDecodeError as e:
            errors.append({"line": i, "error": f"invalid JSON: {e.msg}"})
        except TuningError as e:
            errors.append({"line": i, "error": str(e)})
        if len(errors) >= 50:
            break
    return {"examples": examples, "errors": errors, "formats": sorted(formats)}


def save_dataset(name: str, content: str) -> dict:
    if len(content.encode()) > MAX_DATASET_BYTES:
        raise TuningError(f"dataset is larger than {MAX_DATASET_BYTES // 2**20} MB")
    v = validate_dataset(content)
    if not v["examples"]:
        raise TuningError("no valid examples" + (f": line {v['errors'][0]['line']}: {v['errors'][0]['error']}" if v["errors"] else ""))
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    did = uuid.uuid4().hex[:10]
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:60] or "dataset.jsonl"
    path = DATASET_ROOT / f"{did}-{safe}"
    path.write_text(content)
    return {
        "id": did, "name": name, "path": str(path), "num_examples": len(v["examples"]),
        "num_prompt_only": sum(not has_answer(m) for m in v["examples"]),
        "num_preference": sum(isinstance(m, dict) for m in v["examples"]),
        "formats": v["formats"], "errors": v["errors"],
        "preview": v["examples"][:2],
    }


def _dataset_path(did: str) -> Path:
    if not did or not all(c.isalnum() for c in did):
        raise TuningError("bad dataset id")
    matches = list(DATASET_ROOT.glob(f"{did}-*"))
    if not matches:
        raise TuningError(f"dataset {did} not found")
    return matches[0]


# ---------------------------------------------------------------------------
# Tokenisation with response-only loss
# ---------------------------------------------------------------------------
def _fallback_template(msgs, add_generation_prompt=False) -> str:
    out = ""
    for m in msgs:
        out += f"<|{m['role']}|>\n{m['content']}\n"
    if add_generation_prompt:
        out += "<|assistant|>\n"
    return out


def encode_example(tok, msgs: list[dict], max_len: int, train_on_prompt: bool = False) -> tuple[list[int], list[int]] | None:
    """Token ids + labels (-100 everywhere except assistant turns, unless train_on_prompt: then every token)."""
    has_tpl = bool(getattr(tok, "chat_template", None))

    def ids_of(ms, gen=False):
        if has_tpl:
            r = tok.apply_chat_template(ms, add_generation_prompt=gen, tokenize=True)
            return list(r["input_ids"] if isinstance(r, dict) or hasattr(r, "keys") else r)
        text = _fallback_template(ms, gen)
        return ([tok.bos_token_id] if tok.bos_token_id is not None else []) + tok(text, add_special_tokens=False)["input_ids"]

    full = ids_of(msgs)
    if not has_tpl and tok.eos_token_id is not None:
        full = full + [tok.eos_token_id]
    labels = [-100] * len(full)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        start = len(ids_of(msgs[:i], gen=True))
        end = len(ids_of(msgs[: i + 1])) if i + 1 < len(msgs) else len(full)
        for j in range(start, min(end, len(full))):
            labels[j] = full[j]
    if train_on_prompt:
        labels = list(full)
    full, labels = full[:max_len], labels[:max_len]
    if all(l == -100 for l in labels):
        return None          # response fell entirely outside max_len
    return full, labels


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
@dataclass
class TuningConfig:
    base_model: str
    train_dataset: str
    validation_dataset: str | None = None
    method: str = "lora"                  # lora | full | qlora
    epochs: int = 3
    learning_rate: float | None = None     # default depends on method
    batch_size: int = 4
    grad_accum: int = 1
    max_seq_len: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"
    warmup_ratio: float = 0.03
    seed: int = 42
    # distillation
    task: str = "sft"                      # sft | distill
    teacher_model: str | None = None
    distill_mode: str = "sequence"         # sequence | logits
    temperature: float = 2.0               # logit mode: softening of both distributions
    kd_alpha: float = 0.5                  # logit mode: weight of the KL term (rest = normal loss)
    teacher_max_new_tokens: int = 256      # length of the teacher's answers
    # preference tuning
    dpo_beta: float = 0.1                  # how far the tuned model may move from the base
    # resume
    resume_from: str | None = None         # a checkpoint folder of an earlier job
    # optimisation (were fixed before)
    weight_decay: float = 0.0              # AdamW decoupled weight decay
    lr_scheduler: str = "cosine"           # cosine | linear | constant (all after the warm-up)
    max_grad_norm: float = 1.0             # gradient clipping (0 = off)
    max_steps: int = 0                     # stop after this many optimizer steps (0 = run all epochs)
    gradient_checkpointing: str = "auto"   # auto (models > 1B) | on | off: memory vs speed
    # data
    train_on_prompt: bool = False          # loss on every token, not only the answers
    neftune_alpha: float = 0.0             # NEFTune: noise on input embeddings while training (0 = off; ~5 typical)
    # LoRA variants
    use_rslora: bool = False               # rank-stabilised scaling alpha / sqrt(r) instead of alpha / r
    use_dora: bool = False                 # DoRA: learn a per-column magnitude as well as the low-rank direction
    modules_to_save: str = ""              # extra modules trained fully, e.g. "embed_tokens,lm_head" (new tokens)
    # packing
    packing: bool = False                  # pack several short examples into one max_seq_len sequence
    # optimizer
    optimizer: str = "adamw"               # adamw | adamw_8bit (bitsandbytes, NVIDIA) | adafactor | sgd
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    # evaluation / early stopping
    eval_steps: int = 0                    # validation loss every N optimizer steps (0 = once per epoch)
    early_stopping_patience: int = 0       # stop after N evaluations without improvement (0 = off)
    early_stopping_min_delta: float = 0.0  # an improvement must lower the validation loss by more than this
    load_best_at_end: bool = False         # LoRA / QLoRA: finish with the adapter from the best evaluation
    # QLoRA on NVIDIA (bitsandbytes)
    qlora_quant_type: str = "nf4"          # nf4 | fp4
    qlora_double_quant: bool = True        # also quantise the quantisation constants (~0.4 bits / weight saved)
    qlora_compute_dtype: str = "auto"      # auto (bf16 if supported, else fp16) | bf16 | fp16 | fp32

    def check(self):
        if self.method not in ("lora", "full", "qlora"):
            raise TuningError("method must be lora, full or qlora")
        if not 1 <= self.epochs <= 20:
            raise TuningError("epochs must be 1–20")
        if not 1 <= self.batch_size <= 64 or not 1 <= self.grad_accum <= 64:
            raise TuningError("batch_size and grad_accum must be 1–64")
        if not 32 <= self.max_seq_len <= 8192:
            raise TuningError("max_seq_len must be 32–8192")
        if not 1 <= self.lora_r <= 256:
            raise TuningError("lora_r must be 1–256")
        if self.learning_rate is not None and not 0 < self.learning_rate < 1:
            raise TuningError("learning_rate must be between 0 and 1")
        if self.task not in ("sft", "distill", "dpo"):
            raise TuningError("task must be sft, distill or dpo")
        if self.task == "dpo":
            if self.method not in ("lora", "qlora"):
                raise TuningError("DPO needs LoRA or QLoRA: the base model (adapters off) is the reference, "
                                  "so full fine-tuning would need a second copy of the model")
            if not 0.01 <= self.dpo_beta <= 1:
                raise TuningError("dpo_beta must be 0.01–1")
            if self.learning_rate is None:
                self.learning_rate = 5e-5
        if self.resume_from:
            rp = Path(self.resume_from).expanduser().resolve()
            if not rp.is_dir() or not rp.is_relative_to(TUNING_ROOT.resolve()):
                raise TuningError("resume_from must be a checkpoint folder of an earlier tuning job")
            self.resume_from = str(rp)
        if self.task == "distill":
            if not self.teacher_model:
                raise TuningError("distillation needs a teacher model")
            if self.teacher_model.strip() == self.base_model.strip():
                raise TuningError("the teacher and the student must be different models")
            if self.distill_mode not in ("sequence", "logits"):
                raise TuningError("distill_mode must be sequence or logits")
            if not 0.5 <= self.temperature <= 10:
                raise TuningError("temperature must be 0.5–10")
            if not 0 <= self.kd_alpha <= 1:
                raise TuningError("kd_alpha must be 0–1")
            if not 16 <= self.teacher_max_new_tokens <= 2048:
                raise TuningError("teacher answer length must be 16–2048 tokens")
        if not 0 <= self.weight_decay <= 1:
            raise TuningError("weight_decay must be 0–1")
        if self.lr_scheduler not in ("cosine", "linear", "constant"):
            raise TuningError("lr_scheduler must be cosine, linear or constant")
        if not 0 <= self.max_grad_norm <= 100:
            raise TuningError("max_grad_norm must be 0–100 (0 turns clipping off)")
        if not 0 <= self.max_steps <= 1_000_000:
            raise TuningError("max_steps must be 0 (no limit) or a positive number")
        if self.gradient_checkpointing not in ("auto", "on", "off"):
            raise TuningError("gradient_checkpointing must be auto, on or off")
        if not 0 <= self.neftune_alpha <= 50:
            raise TuningError("neftune_alpha must be 0–50")
        if self.method == "full" and (self.use_rslora or self.use_dora or self.modules_to_save.strip()):
            raise TuningError("rsLoRA, DoRA and extra trained modules are LoRA options; full fine-tuning trains everything")
        if (self.use_dora or self.modules_to_save.strip()) and self.method != "lora":
            raise TuningError("DoRA and extra trained modules need plain LoRA (method lora): their merge isn't a simple "
                              "low-rank update, so the final model is merged in memory from full-precision weights")
        if self.packing and self.task == "dpo":
            raise TuningError("packing doesn't apply to DPO (chosen / rejected must stay separate pairs)")
        if self.packing and self.task == "distill" and self.distill_mode == "logits":
            raise TuningError("packing isn't supported with logit distillation (the teacher sees unpacked sequences)")
        if self.optimizer not in ("adamw", "adamw_8bit", "adafactor", "sgd"):
            raise TuningError("optimizer must be adamw, adamw_8bit, adafactor or sgd")
        if not (0 <= self.adam_beta1 < 1 and 0 <= self.adam_beta2 < 1):
            raise TuningError("Adam betas must be in [0, 1)")
        if not 0 <= self.eval_steps <= 1_000_000:
            raise TuningError("eval_steps must be 0 (once per epoch) or a positive number")
        if not 0 <= self.early_stopping_patience <= 1000 or self.early_stopping_min_delta < 0:
            raise TuningError("early stopping: patience 0–1000, min_delta ≥ 0")
        if (self.early_stopping_patience or self.load_best_at_end) and not self.validation_dataset:
            raise TuningError("early stopping and 'best checkpoint at the end' need a validation dataset")
        if self.load_best_at_end and self.method == "full":
            raise TuningError("'best checkpoint at the end' is for LoRA / QLoRA (for full fine-tuning use the per-epoch checkpoints)")
        if self.qlora_quant_type not in ("nf4", "fp4"):
            raise TuningError("qlora_quant_type must be nf4 or fp4")
        if self.qlora_compute_dtype not in ("auto", "bf16", "fp16", "fp32"):
            raise TuningError("qlora_compute_dtype must be auto, bf16, fp16 or fp32")
        if self.learning_rate is None:
            self.learning_rate = 2e-5 if self.method == "full" else 2e-4


def bnb_config_kwargs(cfg: "TuningConfig", half) -> dict:
    """bitsandbytes 4-bit settings for QLoRA on NVIDIA."""
    import torch
    compute = {"auto": half, "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg.qlora_compute_dtype]
    return {"load_in_4bit": True, "bnb_4bit_quant_type": cfg.qlora_quant_type,
            "bnb_4bit_use_double_quant": cfg.qlora_double_quant, "bnb_4bit_compute_dtype": compute}


def make_optimizer(cfg: "TuningConfig", params):
    import torch
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, betas=(cfg.adam_beta1, cfg.adam_beta2))
    if cfg.optimizer == "adamw_8bit":       # optimizer state in 8 bits: ~75% less optimizer memory (NVIDIA)
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, betas=(cfg.adam_beta1, cfg.adam_beta2))
    if cfg.optimizer == "adafactor":        # factored second moments: far less memory than Adam for big matrices
        from transformers.optimization import Adafactor
        return Adafactor(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, relative_step=False,
                         scale_parameter=False, warmup_init=False)
    return torch.optim.SGD(params, lr=cfg.learning_rate, momentum=0.9, weight_decay=cfg.weight_decay)


def pack_examples(examples: list, max_len: int) -> list:
    """First-fit-decreasing packing of (ids, labels) into sequences of at most max_len tokens.
    Returns (ids, labels, position_ids) with positions restarting for every example."""
    bins: list[list] = []
    room: list[int] = []
    for ex in sorted(examples, key=lambda e: -len(e[0])):
        n = len(ex[0])
        k = next((i for i, r in enumerate(room) if r >= n), None)
        if k is None:
            bins.append([ex])
            room.append(max_len - n)
        else:
            bins[k].append(ex)
            room[k] -= n
    out = []
    for b in bins:
        ids, lab, pos = [], [], []
        for a, l in b:
            ids += a
            lab += [-100] + l[1:]           # never predict an example's first token from the previous one
            pos += list(range(len(a)))
        out.append((ids, lab, pos))
    return out


def qlora_backend() -> str:
    """bitsandbytes on NVIDIA GPUs (fast fused kernels), the built-in NF4 code everywhere else."""
    return "bitsandbytes" if hardware.bnb_available()[0] else "built-in NF4"


def qlora_available() -> tuple[bool, str]:
    return True, qlora_backend()


def _device():
    return hardware.device()


def _check_size(kind: str, n: int, what: str):
    limit = hardware.max_params(kind)
    if n > limit:
        hw = hardware.info()
        raise TuningError(f"{what}: {n / 1e9:.1f}B parameters needs more memory than this {hw['name']} has "
                          f"({hw['memory_bytes'] / 2**30:.0f} GB; limit for this mode ~{limit / 1e9:.1f}B)")


@dataclass
class Job:
    id: str
    config: TuningConfig
    status: str = "queued"                 # queued | running | completed | failed | cancelled
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    step: int = 0
    total_steps: int = 0
    epoch: float = 0.0
    train_loss: list = field(default_factory=list)   # [step, loss]
    val_loss: list = field(default_factory=list)     # [step, loss, epoch]
    tokens_per_s: float | None = None
    num_train: int = 0
    num_skipped: int = 0
    trainable_params: int = 0
    total_params: int = 0
    device: str = ""
    output_dir: str = ""
    final_model: str | None = None
    checkpoints: list = field(default_factory=list)
    delta: list | None = None             # per-module weight change after tuning
    phase: str = ""                       # "teacher" (answering prompts) | "training"
    teacher_done: int = 0
    teacher_total: int = 0
    labelled_path: str | None = None
    kd_loss: list = field(default_factory=list)      # [step, KL term] (logit distillation)
    teacher_params: int = 0
    total_params_hint: int = 0            # from the checkpoint headers, before loading
    qlora_backend: str | None = None
    memory_mb: int = 0                    # weights + buffers in memory while training
    eval: dict | None = None              # perplexity before/after + sample answers
    reward_acc: list = field(default_factory=list)   # DPO: [step, share of pairs where chosen beats rejected]
    archived: bool = False                # hidden from the job list unless asked for
    num_packed: int = 0                   # sequences after packing (0 = not packed)
    best_val: float | None = None         # lowest validation loss seen
    best_step: int | None = None
    stopped_early: str | None = None      # why training stopped before the planned steps
    final_from_step: int | None = None    # the final model's weights come from this step (best evaluation)
    _cancel: bool = False

    def public(self) -> dict:
        d = asdict(self)
        d.pop("_cancel", None)
        d["config"] = asdict(self.config)
        return d


_jobs: dict[str, Job] = {}
_queue_lock = threading.Lock()
_worker: threading.Thread | None = None
_live = {"job": None, "model": None, "tok": None}   # model kept in memory for compare


def list_jobs(archived: bool = False) -> list[dict]:
    """Jobs, newest first: active ones, or (archived=True) the archived ones."""
    if not _jobs:
        _load_jobs_from_disk()
    return [j.public() for j in sorted(_jobs.values(), key=lambda j: -j.created) if j.archived == archived]


def archive_job(jid: str, archived: bool = True) -> Job:
    job = get_job(jid)
    if archived and job.status in ("queued", "running"):
        raise TuningError("cancel the job before archiving it")
    job.archived = bool(archived)
    _persist(job)
    return job


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def delete_job(jid: str) -> dict:
    """Remove a finished job and its folder (checkpoints, final model, logs) from the SSD."""
    import shutil
    job = get_job(jid)
    if job.status in ("queued", "running"):
        raise TuningError("cancel the job before deleting it")
    out = Path(job.output_dir).resolve()
    if not out.is_relative_to(TUNING_ROOT.resolve()) or out == TUNING_ROOT.resolve():
        raise TuningError("refusing to delete a folder outside the tuning output folder")
    freed = _dir_bytes(out)
    if _live.get("job") == jid:
        release_live()
    shutil.rmtree(out, ignore_errors=True)
    _jobs.pop(jid, None)
    return {"deleted": jid, "freed_bytes": freed}


def job_disk_bytes(jid: str) -> int:
    return _dir_bytes(Path(get_job(jid).output_dir))


def get_job(jid: str) -> Job:
    if jid not in _jobs:
        _load_jobs_from_disk()
    if jid not in _jobs:
        raise TuningError(f"no job {jid}")
    return _jobs[jid]


def _load_jobs_from_disk():
    if not TUNING_ROOT.exists():
        return
    for f in TUNING_ROOT.glob("*/job.json"):
        try:
            d = json.loads(f.read_text())
            if d["id"] in _jobs:
                continue
            cfg = TuningConfig(**d.pop("config"))
            if d.get("status") in ("queued", "running"):
                d["status"], d["error"] = "failed", "interrupted (server restarted)"
            _jobs[d["id"]] = Job(config=cfg, **{k: v for k, v in d.items() if k in Job.__dataclass_fields__})
        except Exception:
            continue


def _persist(job: Job):
    out = Path(job.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.json").write_text(json.dumps(job.public(), indent=1))


def _same_vocab(a: str, b: str) -> bool:
    import transformers
    ta, tb = transformers.AutoTokenizer.from_pretrained(a), transformers.AutoTokenizer.from_pretrained(b)
    return ta.get_vocab() == tb.get_vocab()


def create_job(cfg: TuningConfig, num_params: int, teacher_params: int | None = None) -> Job:
    cfg.check()
    if cfg.task == "distill":
        if teacher_params:
            _check_size("inference", teacher_params, "teacher")
        if cfg.distill_mode == "logits" and teacher_params:
            # both in memory: express the teacher in "student-mode" parameter units
            per = {"full": 18.0, "lora": 3.0, "qlora": 1.2}[cfg.method]
            _check_size(cfg.method, num_params + int(teacher_params * 2.5 / per),
                        "logit distillation keeps teacher + student in memory together; use sequence-level")
            if not _same_vocab(cfg.base_model, cfg.teacher_model):
                raise TuningError("logit distillation needs the same tokenizer for teacher and student "
                                  "(e.g. Qwen2.5-1.5B -> Qwen2.5-0.5B); use sequence-level for different model families")
    exs = _load_examples(cfg.train_dataset)
    n_pref = sum(isinstance(m, dict) for m in exs)
    if cfg.task == "dpo" and not n_pref:
        raise TuningError("DPO needs preference examples: {\"prompt\": …, \"chosen\": …, \"rejected\": …}")
    if cfg.task != "dpo" and n_pref == len(exs):
        raise TuningError("this is a preference dataset (chosen / rejected): choose the DPO task")
    if cfg.task == "sft":
        missing = sum(not has_answer(m) for m in exs if isinstance(m, list))
        if missing == len(exs):
            raise TuningError("this dataset has prompts only: supervised tuning needs completions "
                              "(or choose Distillation so a teacher model writes them)")
    hint = {"full": "use LoRA or QLoRA", "lora": "use QLoRA", "qlora": "pick a smaller model"}[cfg.method]
    kind = "qlora_builtin" if cfg.method == "qlora" and qlora_backend() == "built-in NF4" else cfg.method
    _check_size(kind, num_params, f"{cfg.method.upper()} ({hint})")
    bnb_ok, why = hardware.bnb_available()
    if cfg.optimizer == "adamw_8bit" and not bnb_ok:
        raise TuningError(f"8-bit AdamW needs bitsandbytes on an NVIDIA GPU ({why}); use adamw or adafactor here")
    if cfg.method == "qlora" and qlora_backend() == "built-in NF4" and cfg.qlora_quant_type != "nf4":
        raise TuningError("FP4 quantisation needs bitsandbytes on an NVIDIA GPU; the built-in QLoRA here uses NF4")
    _dataset_path(cfg.train_dataset)
    if cfg.validation_dataset:
        _dataset_path(cfg.validation_dataset)
    jid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    job = Job(id=jid, config=cfg, output_dir=str(TUNING_ROOT / jid), teacher_params=teacher_params or 0,
              total_params_hint=num_params)
    _jobs[jid] = job
    _persist(job)
    _start_worker()
    return job


def cancel_job(jid: str) -> Job:
    job = get_job(jid)
    if job.status in ("queued", "running"):
        job._cancel = True
        if job.status == "queued":
            job.status = "cancelled"
            _persist(job)
    return job


def _start_worker():
    global _worker
    with _queue_lock:
        if _worker and _worker.is_alive():
            return
        _worker = threading.Thread(target=_work_loop, daemon=True, name="tuning")
        _worker.start()


def _work_loop():
    while True:
        queued = sorted((j for j in _jobs.values() if j.status == "queued"), key=lambda j: j.created)
        if not queued:
            return
        job = queued[0]
        try:
            _run(job)
        except Exception as e:  # report, keep the worker alive for the next job
            from model_viz.core.downloads import DownloadCancelled
            if isinstance(e, DownloadCancelled) or job._cancel:
                job.status, job.error = "cancelled", None
            else:
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"
        job.finished = time.time()
        _persist(job)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _load_examples(did: str) -> list[list[dict]]:
    return validate_dataset(_dataset_path(did).read_text())["examples"]


def _batches(data, bs, rng):
    idx = list(range(len(data)))
    rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [data[j] for j in idx[i: i + bs]]


def _collate(batch, pad_id, device):
    import torch
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, x in enumerate(batch):
        a, b = x[0], x[1]
        ids[i, : len(a)] = torch.tensor(a)
        lab[i, : len(b)] = torch.tensor(b)
        att[i, : len(a)] = 1
    return ids.to(device), att.to(device), lab.to(device)


def _positions(batch, device):
    """Position ids for packed sequences (restart per example), else None (the model's default)."""
    import torch
    if not batch or len(batch[0]) != 3 or not isinstance(batch[0][2], list):
        return None
    L = max(len(x[0]) for x in batch)
    pos = torch.zeros((len(batch), L), dtype=torch.long)
    for i, x in enumerate(batch):
        pos[i, : len(x[2])] = torch.tensor(x[2])
    return pos.to(device)


def _run(job: Job):
    import torch
    import transformers
    from model_viz.interpret import steering

    cfg = job.config
    job.status, job.started = "running", time.time()
    _persist(job)
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    # free the shared model slot (steering / previous compare model)
    steering.unload()
    _live.update(job=None, model=None, tok=None)

    device = _device()
    job.device = device
    from model_viz.core.downloads import ensure_downloaded
    job.phase = "downloading"
    base_path = ensure_downloaded(cfg.base_model, f"Tuning job {job.id}: base model", should_cancel=lambda: job._cancel)
    tok = transformers.AutoTokenizer.from_pretrained(base_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    out = Path(job.output_dir)
    raw_train = _load_examples(cfg.train_dataset)
    teacher = None
    if cfg.task == "distill":
        raw_train, teacher = _teacher_phase(job, raw_train, device)
        if job._cancel:
            job.status = "cancelled"
            _persist(job)
            return
    elif cfg.task == "dpo":
        raw_train = [m for m in raw_train if isinstance(m, dict)]
    else:
        raw_train = [m for m in raw_train if isinstance(m, list) and has_answer(m)]
    job.phase = "training"
    _persist(job)

    encode = (lambda m: _encode_pair(tok, m, cfg.max_seq_len)) if cfg.task == "dpo" else \
             (lambda m: encode_example(tok, m, cfg.max_seq_len, cfg.train_on_prompt))
    train = [encode(m) for m in raw_train]
    job.num_skipped = sum(e is None for e in train)
    train = [e for e in train if e]
    raw_val = _load_examples(cfg.validation_dataset) if cfg.validation_dataset else []
    raw_val = [m for m in raw_val if (isinstance(m, dict) if cfg.task == "dpo" else isinstance(m, list) and has_answer(m))]
    val = [e for e in (encode(m) for m in raw_val) if e]
    samples = _sample_prompts(raw_val or raw_train)
    if not train:
        raise TuningError("no usable training examples after tokenisation (responses beyond max_seq_len?)")
    job.num_train = len(train)
    if cfg.packing and cfg.task != "dpo":
        train = pack_examples(train, cfg.max_seq_len)
        job.num_packed = len(train)

    hw = hardware.info()
    half = torch.bfloat16 if hw["bf16"] else torch.float16
    # precision: full FT keeps fp32 master weights (bf16 autocast on CUDA); LoRA/QLoRA freeze the
    # base, so it can sit in half precision on CUDA, and on Mac/CPU too once it's large
    if cfg.method == "full":
        dtype = torch.float32
    elif device == "cuda":
        dtype = half
    else:
        dtype = torch.float32 if job.total_params_hint < 1_200_000_000 else torch.bfloat16
    targets = cfg.target_modules if cfg.target_modules == "all-linear" else [t.strip() for t in cfg.target_modules.split(",") if t.strip()]
    job.qlora_backend = qlora_backend() if cfg.method == "qlora" else None
    load_kw = {}
    if job.qlora_backend == "bitsandbytes":
        load_kw["quantization_config"] = transformers.BitsAndBytesConfig(**bnb_config_kwargs(cfg, half))
        load_kw["device_map"] = {"": 0}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        cfg.resume_from if (cfg.resume_from and cfg.method == "full") else base_path, dtype=dtype, **load_kw)
    job.total_params = sum(p.numel() for p in model.parameters())
    if job.qlora_backend != "bitsandbytes":
        model.to(device)

    if cfg.method == "lora" or job.qlora_backend == "bitsandbytes":
        import peft
        if job.qlora_backend == "bitsandbytes":
            model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=job.total_params > 1_000_000_000)
        extra = [m.strip() for m in cfg.modules_to_save.split(",") if m.strip()]
        model = peft.get_peft_model(model, peft.LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=targets, task_type="CAUSAL_LM", use_rslora=cfg.use_rslora, use_dora=cfg.use_dora,
            modules_to_save=extra or None))
    elif job.qlora_backend == "built-in NF4":
        from model_viz.training import nf4
        nf4.apply_qlora(model, targets, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, dtype, rslora=cfg.use_rslora)
        _free_mem()
    ckpt_on = {"on": True, "off": False}.get(cfg.gradient_checkpointing, job.total_params > 1_000_000_000)
    if ckpt_on:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if cfg.neftune_alpha > 0:
        # NEFTune (Jain et al. 2023): uniform noise on the input embeddings, training only
        emb = model.get_input_embeddings()

        def _neftune(mod, args, out):
            if not mod.training:
                return out
            dims = out.shape[1] * out.shape[2]
            mag = cfg.neftune_alpha / math.sqrt(dims)
            return out + torch.zeros_like(out).uniform_(-mag, mag)
        emb.register_forward_hook(_neftune)
    job.trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    job.memory_mb = round(_model_bytes(model) / 2**20)
    amp = (lambda: torch.autocast("cuda", dtype=half)) if device == "cuda" and cfg.method == "full" else contextlib.nullcontext
    # fp16 (GPUs without bf16, e.g. T4/V100) needs loss scaling so small gradients don't underflow
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" and cfg.method == "full" and half == torch.float16 else None

    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(cfg, params)
    steps_per_epoch = math.ceil(len(train) / cfg.batch_size / cfg.grad_accum)
    job.total_steps = steps_per_epoch * cfg.epochs
    if cfg.max_steps:
        job.total_steps = min(job.total_steps, cfg.max_steps)
    warmup = max(1, int(cfg.warmup_ratio * job.total_steps))

    def lr_factor(s):
        frac = min(1.0, s / max(1, job.total_steps))
        decay = {"cosine": 0.5 * (1 + math.cos(math.pi * frac)), "linear": 1.0 - frac, "constant": 1.0}[cfg.lr_scheduler]
        return min(1.0, (s + 1) / warmup) * max(0.0, decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    clip = cfg.max_grad_norm
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def adapters_off():
        if hasattr(model, "disable_adapter"):
            return model.disable_adapter()
        from model_viz.training import nf4
        return nf4.adapters_disabled(model)

    def evaluate():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val), cfg.batch_size):
                chunk = val[i: i + cfg.batch_size]
                if cfg.task == "dpo":
                    loss, _, _ = _dpo_loss(model, chunk, tok.pad_token_id, device, cfg.dpo_beta, adapters_off, amp)
                else:
                    ids, att, lab = _collate(chunk, tok.pad_token_id, device)
                    with amp():
                        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
                tot += float(loss) * len(chunk)
                n += len(chunk)
        model.train()
        return tot / max(1, n)

    # --- before training: the base model's answers and validation loss (for the evaluation)
    job.phase = "evaluating base"
    _persist(job)
    base_answers = [_generate(model, tok, s["prompt"], device) for s in samples]
    base_val = evaluate() if val and cfg.task != "dpo" else None
    if cfg.resume_from:
        _load_resume(model, cfg, job)
    job.phase = "training"
    _persist(job)

    # evaluation during training + early stopping (+ remembering the best adapter for load_best_at_end)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    es = {"best": None, "bad": 0, "state": None, "last": -1}

    def record_eval(epoch_mark) -> bool:
        """Evaluate now (once per step); returns True when early stopping says stop."""
        if not val or es["last"] == job.step:
            return False
        es["last"] = job.step
        v = evaluate()
        job.val_loss.append([job.step, round(v, 5), epoch_mark])
        if es["best"] is None or v < es["best"] - cfg.early_stopping_min_delta:
            es["best"], es["bad"] = v, 0
            job.best_val, job.best_step = round(v, 5), job.step
            if cfg.load_best_at_end:
                es["state"] = {n: p.detach().to("cpu", copy=True) for n, p in trainable}
            return False
        es["bad"] += 1
        if cfg.early_stopping_patience and es["bad"] >= cfg.early_stopping_patience and job.step < job.total_steps:
            job.stopped_early = (f"stopped early at step {job.step}: no improvement in {es['bad']} evaluation(s); "
                                 f"best validation loss {es['best']:.4f} at step {job.best_step}")
            return True
        return False

    def eval_due() -> bool:
        return bool(cfg.eval_steps) and job.step % cfg.eval_steps == 0

    stop = False
    model.train()
    t0, tokens = time.time(), 0
    for epoch in range(cfg.epochs):
        micro = 0
        opt.zero_grad()
        for batch in _batches(train, cfg.batch_size, rng):
            if stop or (cfg.max_steps and job.step >= cfg.max_steps):
                break
            if job._cancel:
                job.status = "cancelled"
                _persist(job)
                return
            if cfg.task == "dpo":
                loss, acc, ntok = _dpo_loss(model, batch, tok.pad_token_id, device, cfg.dpo_beta, adapters_off, amp)
                last_acc = acc
                att = torch.tensor(ntok)
                (scaler.scale(loss / cfg.grad_accum) if scaler else loss / cfg.grad_accum).backward()
                tokens += ntok
                micro += 1
                if micro % cfg.grad_accum == 0:
                    _optimizer_step(opt, params, scaler, clip)
                    sched.step()
                    opt.zero_grad()
                    job.step += 1
                    job.epoch = job.step / steps_per_epoch
                    job.train_loss.append([job.step, round(float(loss.detach()), 5)])
                    job.reward_acc.append([job.step, round(last_acc, 4)])
                    job.tokens_per_s = round(tokens / max(1e-6, time.time() - t0), 1)
                    if job.step % 10 == 0:
                        _persist(job)
                    if eval_due() and record_eval(round(job.epoch, 2)):
                        stop = True
                continue
            ids, att, lab = _collate(batch, tok.pad_token_id, device)
            pos = _positions(batch, device)
            with amp():
                res = model(input_ids=ids, attention_mask=att, labels=lab, **({"position_ids": pos} if pos is not None else {}))
            loss = res.loss
            if teacher is not None:          # logit distillation: match the teacher's distribution
                kd = _kd_loss(res.logits, teacher, ids, att, lab, cfg.temperature)
                loss = cfg.kd_alpha * kd + (1 - cfg.kd_alpha) * loss
                last_kd = float(kd.detach())
            loss = loss / cfg.grad_accum
            (scaler.scale(loss) if scaler else loss).backward()
            tokens += int(att.sum())
            micro += 1
            if micro % cfg.grad_accum == 0:
                _optimizer_step(opt, params, scaler, clip)
                sched.step()
                opt.zero_grad()
                job.step += 1
                job.epoch = job.step / steps_per_epoch
                job.train_loss.append([job.step, round(float(loss.detach()) * cfg.grad_accum, 5)])
                if teacher is not None:
                    job.kd_loss.append([job.step, round(last_kd, 5)])
                job.tokens_per_s = round(tokens / max(1e-6, time.time() - t0), 1)
                if job.step % 10 == 0:
                    _persist(job)
                if eval_due() and record_eval(round(job.epoch, 2)):
                    stop = True
        if micro % cfg.grad_accum and not stop:
            _optimizer_step(opt, params, scaler, clip)
            sched.step()
            opt.zero_grad()
        if record_eval(epoch + 1):
            stop = True
        # one checkpoint per epoch, keep the newest MAX_KEPT_CHECKPOINTS
        cp = ckpt_dir / f"checkpoint-{job.step}"
        if job.qlora_backend == "built-in NF4":
            from model_viz.training import nf4
            nf4.save_adapter(model, cp, cfg.base_model, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, targets)
        else:
            model.save_pretrained(cp)
        job.checkpoints.append(cp.name)
        while len(job.checkpoints) > MAX_KEPT_CHECKPOINTS:
            shutil.rmtree(ckpt_dir / job.checkpoints.pop(0), ignore_errors=True)
        _persist(job)
        if stop or (cfg.max_steps and job.step >= cfg.max_steps):
            break

    if es["state"] is not None and job.best_step is not None and job.best_step != job.step:
        # finish with the adapter from the best evaluation (LoRA / QLoRA: only the adapters are copied)
        with torch.no_grad():
            for n, p in trainable:
                p.copy_(es["state"][n].to(p.device, p.dtype))
        job.final_from_step = job.best_step

    # final/: a merged, directly loadable model (+ the adapter for LoRA)
    final = ckpt_dir / "final"
    if cfg.method in ("lora", "qlora"):
        if job.qlora_backend == "built-in NF4":
            from model_viz.training import nf4
            nf4.save_adapter(model, final / "adapter", cfg.base_model, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, targets)
            job.delta = nf4.lora_delta(model)
        else:
            model.save_pretrained(final / "adapter")
            job.delta = _lora_delta(model)
        # final/ = base + adapter, merged one tensor at a time from the original (full-precision)
        # base files: memory stays ~one tensor, and the live model keeps its adapter for comparison
        job.phase = "merging"
        _persist(job)
        from model_viz.ops import model_ops
        try:
            if cfg.use_dora or cfg.modules_to_save.strip():
                # not a plain low-rank update: peft's own exact merge, in memory (full-precision base: method lora)
                raise model_ops.OpsError("DoRA / modules_to_save")
            model_ops.merge_lora(cfg.base_model, str(final / "adapter"), str(final))
        except model_ops.OpsError as e:       # base isn't safetensors: fall back to an in-memory merge
            if job.qlora_backend == "built-in NF4":
                raise TuningError(f"couldn't merge the adapter: {e}") from e
            import copy
            copy.deepcopy(model).merge_and_unload().save_pretrained(final, safe_serialization=True)
    else:
        model.save_pretrained(final, safe_serialization=True)
        job.delta = None
    tok.save_pretrained(final)
    job.final_model = str(final)
    job.phase = "evaluating tuned model"
    _persist(job)
    tuned_answers = [_generate(model, tok, s["prompt"], device) for s in samples]
    # the final model is the best evaluation's adapter when load_best_at_end restored it
    final_val = job.best_val if job.final_from_step is not None else (job.val_loss[-1][1] if job.val_loss else None)
    job.eval = {
        "base_val_loss": base_val, "final_val_loss": final_val,
        "base_perplexity": round(math.exp(base_val), 3) if base_val is not None and base_val < 50 else None,
        "final_perplexity": round(math.exp(final_val), 3) if final_val is not None and cfg.task != "dpo" and final_val < 50 else None,
        "dpo_val_accuracy": None,
        "samples": [{"prompt": s["prompt"][-1]["content"], "reference": s["reference"], "base": b, "tuned": t}
                    for s, b, t in zip(samples, base_answers, tuned_answers)],
    }
    job.status = "completed"
    model.eval()
    _live.update(job=job.id, model=model, tok=tok)    # kept for base-vs-tuned comparison
    _persist(job)


def _encode_pair(tok, ex: dict, max_len: int):
    """A preference example -> (chosen ids, chosen labels, rejected ids, rejected labels)."""
    c = encode_example(tok, ex["prompt"] + [{"role": "assistant", "content": ex["chosen"]}], max_len)
    r = encode_example(tok, ex["prompt"] + [{"role": "assistant", "content": ex["rejected"]}], max_len)
    return (c[0], c[1], r[0], r[1]) if c and r else None


def _seq_logp(model, ids, att, lab):
    """Sum of log-probabilities of the labelled (response) tokens, per row."""
    import torch
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]
    mask = tgt != -100
    picked = logits.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    lp = picked - torch.logsumexp(logits, -1)
    return (lp * mask).sum(-1)


def _dpo_loss(model, batch, pad_id, device, beta, adapters_off, amp):
    """DPO: -log σ(β[(log π(chosen) − log π_ref(chosen)) − (log π(rejected) − log π_ref(rejected))]).
    The reference π_ref is the same model with its adapters switched off (= the base)."""
    import torch
    import torch.nn.functional as F
    rows = [(b[0], b[1]) for b in batch] + [(b[2], b[3]) for b in batch]
    ids, att, lab = _collate(rows, pad_id, device)
    n = len(batch)
    with torch.no_grad(), adapters_off(), amp():
        ref = _seq_logp(model, ids, att, lab)
    with amp():
        pol = _seq_logp(model, ids, att, lab)
    margin = beta * ((pol[:n] - ref[:n]) - (pol[n:] - ref[n:]))
    loss = -F.logsigmoid(margin).mean()
    return loss, float((margin > 0).float().mean()), int(att.sum())


def _sample_prompts(examples, k: int = 3) -> list[dict]:
    """A few prompts (+ their reference answers) to compare base vs tuned answers on."""
    out = []
    for ex in examples[:k]:
        if isinstance(ex, dict):
            out.append({"prompt": ex["prompt"], "reference": ex["chosen"]})
        else:
            idx = max(i for i, m in enumerate(ex) if m["role"] == "assistant") if has_answer(ex) else len(ex)
            out.append({"prompt": ex[:idx], "reference": ex[idx]["content"] if idx < len(ex) else None})
    return [o for o in out if o["prompt"] and o["prompt"][-1]["role"] == "user"]


def _generate(model, tok, msgs, device, n: int = 80) -> str:
    import torch
    if getattr(tok, "chat_template", None):
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    else:
        enc = tok(_fallback_template(msgs, True), return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
    finally:
        if was_training:
            model.train()
    return tok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _load_resume(model, cfg, job):
    """Warm-start the adapters from an earlier job's checkpoint (full FT loads it at model creation)."""
    if cfg.method == "full":
        return
    from safetensors.torch import load_file
    f = Path(cfg.resume_from) / "adapter_model.safetensors"
    if not f.exists():
        raise TuningError(f"{cfg.resume_from} has no adapter_model.safetensors to resume from")
    sd = load_file(str(f))
    if job.qlora_backend == "built-in NF4":
        from model_viz.training import nf4
        mods = dict(nf4.qlora_modules(model))
        hit = 0
        for k, v in sd.items():
            m = re.match(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$", k)
            if m and m.group(1) in mods:
                getattr(mods[m.group(1)], f"lora_{m.group(2)}").data.copy_(v.to(mods[m.group(1)].lora_A.device))
                hit += 1
        if not hit:
            raise TuningError("the checkpoint's adapter doesn't match this model / target modules")
    else:
        import peft
        res = peft.set_peft_model_state_dict(model, sd)
        if getattr(res, "unexpected_keys", None) and len(res.unexpected_keys) == len(sd):
            raise TuningError("the checkpoint's adapter doesn't match this model / target modules")


def _optimizer_step(opt, params, scaler, clip: float = 1.0):
    import torch
    if scaler is not None:
        scaler.unscale_(opt)
    if clip > 0:
        torch.nn.utils.clip_grad_norm_(params, clip)
    if scaler is not None:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()


def _free_mem():
    from model_viz.interpret.steering import _free_memory
    _free_memory()


def _model_bytes(model) -> int:
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            total += t.numel() * t.element_size()
    return total


def _teacher_phase(job: Job, examples: list[list[dict]], device: str):
    """Teacher answers every prompt-only example; writes distillation_labelled_dataset.jsonl.
    Returns (examples with answers, teacher model if it must stay loaded for logit matching)."""
    import torch
    import transformers
    from model_viz.interpret.steering import _free_memory

    cfg = job.config
    job.phase = "teacher"
    todo = [i for i, m in enumerate(examples) if not has_answer(m)]
    job.teacher_total = len(todo)
    _persist(job)
    keep = cfg.distill_mode == "logits"
    if not todo and not keep:
        return examples, None
    from model_viz.core.downloads import ensure_downloaded
    teacher_path = ensure_downloaded(cfg.teacher_model, f"Tuning job {job.id}: teacher", should_cancel=lambda: job._cancel)
    ttok = transformers.AutoTokenizer.from_pretrained(teacher_path)
    if ttok.pad_token_id is None:
        ttok.pad_token = ttok.eos_token
    teacher = transformers.AutoModelForCausalLM.from_pretrained(
        teacher_path, dtype=hardware.inference_dtype(job.teacher_params)).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    labelled = [list(m) for m in examples]
    for n, i in enumerate(todo):
        if job._cancel:
            break
        msgs = examples[i]
        if getattr(ttok, "chat_template", None):
            enc = ttok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        else:
            enc = ttok(_fallback_template(msgs, True), return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            o = teacher.generate(**enc, max_new_tokens=cfg.teacher_max_new_tokens, do_sample=False, pad_token_id=ttok.pad_token_id)
        answer = ttok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        labelled[i] = msgs + [{"role": "assistant", "content": answer}]
        job.teacher_done = n + 1
        if n % 5 == 0:
            _persist(job)

    path = Path(job.output_dir) / "distillation_labelled_dataset.jsonl"
    with open(path, "w") as f:
        for m in labelled:
            if has_answer(m):
                f.write(json.dumps({"messages": m}) + "\n")
    job.labelled_path = str(path)
    if not keep:
        del teacher
        _free_memory()
        teacher = None
    return [m for m in labelled if has_answer(m)], teacher


def _kd_loss(student_logits, teacher, ids, att, lab, T: float):
    """T^2 * KL(teacher || student) on the response tokens, at temperature T."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        t_logits = teacher(input_ids=ids, attention_mask=att).logits
    mask = lab[:, 1:] != -100                       # positions that predict a response token
    s = student_logits[:, :-1][mask]
    t = t_logits[:, :-1][mask]
    v = min(s.shape[-1], t.shape[-1])              # vocab padding can differ between sizes
    s, t = s[:, :v].float(), t[:, :v].float()
    return F.kl_div(F.log_softmax(s / T, -1), F.log_softmax(t / T, -1), log_target=True, reduction="batchmean") * T * T


def _lora_delta(model) -> list[dict]:
    """Relative size of the LoRA update per module: ||B·A·scale|| / ||W||."""
    import torch
    out = []
    for name, mod in model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "base_layer")):
            continue
        for key in mod.lora_A:
            A, B = mod.lora_A[key].weight, mod.lora_B[key].weight
            scale = mod.scaling[key]
            with torch.no_grad():
                d = (B.float() @ A.float()) * scale
                w = mod.base_layer.weight.float()
                rel = float(d.norm() / w.norm().clamp_min(1e-9))
            clean = name.replace("base_model.model.", "")
            out.append({"module": clean, "relative_change": rel, "delta_norm": float(d.norm())})
    return out


def compare(jid: str, prompt: str, max_new_tokens: int = 80) -> dict:
    """Base vs tuned answers, using the LoRA model still in memory (adapter off / on)."""
    import torch
    job = get_job(jid)
    if _live["job"] != jid or _live["model"] is None:
        raise TuningError("comparison is available right after a LoRA job finishes (the model is kept in memory). "
                          "For other jobs, open the final model in the Steering tab.")
    model, tok = _live["model"], _live["tok"]
    from model_viz.training import nf4
    if hasattr(model, "disable_adapter"):
        adapters_off = model.disable_adapter
    elif nf4.qlora_modules(model):
        adapters_off = lambda: nf4.adapters_disabled(model)    # noqa: E731
    else:
        raise TuningError("comparison needs a LoRA / QLoRA job whose adapter is still in memory "
                          "(full fine-tuning replaces the base weights; big models are merged to save memory)")
    prompt = (prompt or "").strip()
    if not prompt or len(prompt) > 4000:
        raise TuningError("prompt must be 1–4000 characters")
    dev = next(model.parameters()).device
    if getattr(tok, "chat_template", None):
        enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
    else:
        enc = tok(_fallback_template([{"role": "user", "content": prompt}], True), return_tensors="pt")
    enc = {k: v.to(dev) for k, v in enc.items()}
    n = max(1, min(int(max_new_tokens), 300))

    def gen():
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.decode(o[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    with adapters_off():
        base = gen()
    return {"base": base, "tuned": gen(), "job": job.id}


def release_live():
    _live.update(job=None, model=None, tok=None)
