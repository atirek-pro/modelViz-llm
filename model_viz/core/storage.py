"""Keep every downloaded model on the external SSD.

All model libraries read their cache location from environment variables, so we
point them at the SSD *before* any of them is imported:

  Hugging Face (transformers, huggingface_hub)  ->  <root>/huggingface
  Kaggle (kagglehub, Gemma Flax weights)        ->  <root>/kagglehub
  PyTorch hub                                   ->  <root>/torch
  Training checkpoints (train_qlora.py)         ->  <root>/checkpoints

Set MODELS_SSD=/Volumes/<drive> (the drive that holds ai-models/) or MODELS_ROOT=<folder>, in the
environment or in a .env file at the project root (git-ignored; Docker Compose reads the same file).
"""

from __future__ import annotations

import os
from pathlib import Path


def _load_dotenv() -> None:
    """MODELS_SSD / MODELS_ROOT from the project's .env, unless already set in the environment."""
    env = Path(__file__).resolve().parents[2] / ".env"
    if not env.is_file():
        return
    for line in env.read_text().splitlines():
        key, sep, val = line.strip().partition("=")
        if sep and key in ("MODELS_SSD", "MODELS_ROOT") and not os.environ.get(key):
            os.environ[key] = val.strip().strip("'\"")


_load_dotenv()
SSD = Path(os.environ.get("MODELS_SSD", "/Volumes/ExternalSSD"))
MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", SSD / "ai-models"))


class StorageError(RuntimeError):
    pass


def configure_storage(required: bool = True) -> Path | None:
    """Point all model caches at MODELS_ROOT. If the SSD is missing:
    required=True raises (never silently fill the internal disk), otherwise returns None."""
    volume_ok = MODELS_ROOT.exists() or (
        SSD.exists() if MODELS_ROOT.is_relative_to(SSD) else MODELS_ROOT.parent.exists()
    )
    if not volume_ok:
        if required:
            raise StorageError(
                f"External SSD not found ({SSD}). Plug it in, or set MODELS_SSD=/Volumes/<name> "
                f"or MODELS_ROOT=<folder>. Refusing to download models to the internal disk."
            )
        return None

    dirs = {
        "HF_HOME": MODELS_ROOT / "huggingface",
        "HF_HUB_CACHE": MODELS_ROOT / "huggingface" / "hub",
        "KAGGLEHUB_CACHE": MODELS_ROOT / "kagglehub",
        "TORCH_HOME": MODELS_ROOT / "torch",
    }
    for var, path in dirs.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(path)       # override: everything goes to the SSD
    (MODELS_ROOT / "checkpoints").mkdir(parents=True, exist_ok=True)
    return MODELS_ROOT
