"""One place that decides where models run and how big they may be.

  NVIDIA GPU (CUDA)  -> bf16 weights when supported, bitsandbytes QLoRA if installed
  Apple Silicon      -> MPS, float32 for small models / bf16 for large ones
  otherwise          -> CPU

Memory limits are derived from the memory the accelerator actually has (GPU
VRAM on CUDA, unified RAM on Apple Silicon / CPU) instead of being fixed.
"""

from __future__ import annotations

import functools
import os

def _total_memory() -> int:
    """Installed RAM in bytes, on any OS (os.sysconf doesn't exist on Windows)."""
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    if hasattr(os, "sysconf"):
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError):
            pass
    return 16 * 2**30   # last resort if nothing can tell us

@functools.lru_cache(maxsize=1)
def info() -> dict:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "name": p.name, "memory_bytes": int(p.total_memory),
                "bf16": bool(torch.cuda.is_bf16_supported()), "count": torch.cuda.device_count()}
    mem = _total_memory()
    if torch.backends.mps.is_available():
        return {"device": "mps", "name": "Apple Silicon GPU", "memory_bytes": int(mem), "bf16": True, "count": 1}
    return {"device": "cpu", "name": "CPU", "memory_bytes": int(mem), "bf16": True, "count": 1}


def device() -> str:
    return info()["device"]


def usable_bytes() -> int:
    """Memory we let one model use: most of the VRAM, ~70% of shared RAM (the OS and app need the rest)."""
    i = info()
    return int(i["memory_bytes"] * (0.9 if i["device"] == "cuda" else 0.7))


def inference_dtype(num_params: int):
    """Precision for running (steering, teacher). Small models stay in float32 for exact results."""
    import torch
    if info()["device"] == "cuda":
        return torch.bfloat16 if info()["bf16"] else torch.float16
    return torch.float32 if num_params < 1_500_000_000 else torch.bfloat16


# bytes of memory needed per parameter (weights + grads + optimiser + headroom for activations)
# "qlora" = bitsandbytes (loads straight into 4-bit); "qlora_builtin" = built-in NF4, which loads the
# base in 16-bit before quantising it, so its peak is ~2 bytes/param while loading
_BYTES_PER_PARAM = {"inference": 2.5, "full": 18.0, "lora": 3.0, "qlora": 1.2, "qlora_builtin": 2.3}


def max_params(kind: str) -> int:
    return int(usable_bytes() / _BYTES_PER_PARAM[kind])


def bnb_available() -> tuple[bool, str]:
    """bitsandbytes 4-bit kernels: NVIDIA only."""
    if info()["device"] != "cuda":
        return False, "bitsandbytes needs an NVIDIA GPU"
    try:
        import bitsandbytes  # noqa: F401
        return True, ""
    except ImportError:
        return False, "bitsandbytes isn't installed (pip install bitsandbytes)"
