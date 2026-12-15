"""Built-in QLoRA that runs on any PyTorch device (Apple MPS, CPU, CUDA).

QLoRA = frozen base weights stored in 4-bit NormalFloat (NF4) + trainable LoRA
adapters. bitsandbytes provides this only on NVIDIA GPUs; this module implements
the same idea in plain PyTorch so it also works on Apple Silicon and in Docker:

  * NF4 quantisation as in the QLoRA paper (Dettmers et al., 2023): the 16 NF4
    code values, blocks of 64 weights, one absmax scale per block, two 4-bit
    codes packed per byte (~0.53 bytes per parameter instead of 2-4)
  * the weight is dequantised on the fly in each forward pass; only the LoRA
    matrices A and B receive gradients
  * adapters are saved in peft's format (adapter_model.safetensors +
    adapter_config.json), so `peft.PeftModel.from_pretrained` can load them
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK = 64
NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0])
_MIDPOINTS = (NF4_CODE[1:] + NF4_CODE[:-1]) / 2


def quantize_nf4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (packed uint8 codes, float32 absmax per block of 64)."""
    flat = w.detach().float().reshape(-1)
    pad = (-flat.numel()) % BLOCK
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(-1, BLOCK)
    absmax = blocks.abs().amax(dim=1).clamp_min(1e-12)
    idx = torch.bucketize(blocks / absmax[:, None], _MIDPOINTS.to(flat.device)).to(torch.uint8).view(-1)
    packed = (idx[0::2] << 4) | idx[1::2]
    return packed, absmax


try:
    import model_viz_core as _core
    if not hasattr(_core, "nf4_dequant"):
        _core = None
except ImportError:
    _core = None


def dequantize_nf4(packed: torch.Tensor, absmax: torch.Tensor, shape, dtype) -> torch.Tensor:
    n = math.prod(shape)
    if _core is not None and packed.device.type == "cpu":
        # Rust: parallel table lookup, ~3x faster than the torch gather on CPU (Docker)
        raw = _core.nf4_dequant(packed.numpy().tobytes(), absmax.float().numpy().tobytes(), n)
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).view(shape).to(dtype)
    hi, lo = (packed >> 4).long(), (packed & 0x0F).long()
    idx = torch.stack([hi, lo], dim=1).view(-1)
    code = NF4_CODE.to(device=packed.device, dtype=torch.float32)
    vals = (code[idx].view(-1, BLOCK) * absmax[:, None]).view(-1)
    n = math.prod(shape)
    return vals[:n].view(shape).to(dtype)


def _is_conv1d(m) -> bool:
    """transformers' Conv1D (GPT-2 family): a linear layer whose weight is stored as [in, out]."""
    try:
        from transformers.pytorch_utils import Conv1D
        return isinstance(m, Conv1D)
    except ImportError:
        return False


def _is_dense(m) -> bool:
    return isinstance(m, nn.Linear) or _is_conv1d(m)


class QLoRALinear(nn.Module):
    """Replacement for nn.Linear or transformers' Conv1D: NF4 frozen weight + trainable low-rank update B·A.
    Conv1D's [in, out] weight is quantised transposed, so the maths is identical; merging gives a Conv1D back
    (original layout) and adapters are saved with peft's fan_in_fan_out convention."""

    def __init__(self, base: nn.Module, r: int, alpha: int, dropout: float, compute_dtype, rslora: bool = False):
        super().__init__()
        self.fan_in_fan_out = _is_conv1d(base)
        w = base.weight.t() if self.fan_in_fan_out else base.weight          # as [out, in]
        self.out_features, self.in_features = w.shape
        self.shape = (self.out_features, self.in_features)
        packed, absmax = quantize_nf4(w)
        self.register_buffer("qweight", packed, persistent=False)
        self.register_buffer("absmax", absmax, persistent=False)
        self.bias = None if base.bias is None else nn.Parameter(base.bias.detach().to(compute_dtype), requires_grad=False)
        self.compute_dtype = compute_dtype
        self.r, self.scaling = r, (alpha / math.sqrt(r) if rslora else alpha / r)   # rsLoRA: alpha / sqrt(r)
        self.rslora = rslora
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))     # same init as peft: B=0 so training starts at the base model
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True

    def dequantized_weight(self, dtype=None):
        return dequantize_nf4(self.qweight, self.absmax, self.shape, dtype or self.compute_dtype)

    def forward(self, x):
        y = F.linear(x.to(self.compute_dtype), self.dequantized_weight(), self.bias)
        if self.enabled:
            upd = (self.dropout(x.float()) @ self.lora_A.t()) @ self.lora_B.t()
            y = y + (upd * self.scaling).to(y.dtype)
        return y

    def delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def merged_linear(self) -> nn.Module:
        w = (self.dequantized_weight(torch.float32) + self.delta()).to(self.compute_dtype)
        if self.fan_in_fan_out:                   # back to a Conv1D with its [in, out] weight
            from transformers.pytorch_utils import Conv1D
            lin = Conv1D(self.out_features, self.in_features).to(device=self.qweight.device, dtype=self.compute_dtype)
            with torch.no_grad():
                lin.weight.copy_(w.t())
                if self.bias is not None:
                    lin.bias.copy_(self.bias)
                else:
                    lin.bias.zero_()
            return lin
        lin = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None,
                        device=self.qweight.device, dtype=self.compute_dtype)
        with torch.no_grad():
            lin.weight.copy_(w)
            if self.bias is not None:
                lin.bias.copy_(self.bias)
        return lin


def _output_heads(model: nn.Module) -> set[int]:
    """The model's output layer(s), found structurally: get_output_embeddings() (LM head), plus any Linear
    that the top-level model owns directly next to its backbone (classification / score heads)."""
    heads = set()
    out = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if out is not None:
        heads.add(id(out))
    for _, child in model.named_children():
        if isinstance(child, nn.Linear):
            heads.add(id(child))
    return heads


def _targets(model: nn.Module, target_modules) -> list[str]:
    names, heads = [], _output_heads(model)
    for name, mod in model.named_modules():
        if not _is_dense(mod) or id(mod) in heads:      # the output head stays full precision
            continue
        if target_modules == "all-linear" or name.split(".")[-1] in target_modules:
            names.append(name)
    return names


def apply_qlora(model: nn.Module, target_modules, r: int, alpha: int, dropout: float, compute_dtype, rslora: bool = False) -> list[str]:
    """Freeze the model, swap target Linear layers for QLoRALinear (NF4 + LoRA)."""
    for p in model.parameters():
        p.requires_grad_(False)
    names = _targets(model, target_modules)
    if not names:
        raise ValueError("no Linear / Conv1D layers matched the target modules")
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        base = getattr(parent, child)
        setattr(parent, child, QLoRALinear(base, r, alpha, dropout, compute_dtype, rslora=rslora))
        del base
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()     # gradient checkpointing needs inputs that require grad
    return names


def qlora_modules(model: nn.Module):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, QLoRALinear)]


@contextlib.contextmanager
def adapters_disabled(model: nn.Module):
    mods = [m for _, m in qlora_modules(model)]
    for m in mods:
        m.enabled = False
    try:
        yield
    finally:
        for m in mods:
            m.enabled = True


def save_adapter(model: nn.Module, out: Path, base_model: str, r: int, alpha: int, dropout: float, targets):
    """peft-compatible adapter files."""
    from safetensors.torch import save_file
    out.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, m in qlora_modules(model):
        tensors[f"base_model.model.{name}.lora_A.weight"] = m.lora_A.detach().float().cpu().contiguous()
        tensors[f"base_model.model.{name}.lora_B.weight"] = m.lora_B.detach().float().cpu().contiguous()
    save_file(tensors, str(out / "adapter_model.safetensors"))
    mods = qlora_modules(model)
    leaf = sorted({n.split(".")[-1] for n, _ in mods})
    fifo = {m.fan_in_fan_out for _, m in mods}
    if len(fifo) > 1:
        # peft has one fan_in_fan_out flag per adapter; a mix can't be described (no known model does this)
        raise ValueError("adapter mixes Linear and Conv1D layers; restrict target_modules to one kind")
    (out / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model,
        "r": r, "lora_alpha": alpha, "lora_dropout": dropout, "target_modules": leaf, "bias": "none",
        "use_rslora": bool(mods and mods[0][1].rslora),
        "fan_in_fan_out": bool(fifo and fifo.pop()), "inference_mode": True, "init_lora_weights": True,
    }, indent=1))
    # kept out of adapter_config.json: peft warns about keys it doesn't know
    (out / "model_viz.json").write_text(json.dumps({"note": "trained with model_viz built-in NF4 QLoRA (4-bit base weights)"}))


def merge_into_model(model: nn.Module) -> nn.Module:
    """Replace every QLoRALinear by a plain Linear holding dequantised weight + LoRA update."""
    for name, m in qlora_modules(model):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, m.merged_linear())
    return model


def lora_delta(model: nn.Module) -> list[dict]:
    out = []
    with torch.no_grad():
        for name, m in qlora_modules(model):
            d = m.delta()
            w = m.dequantized_weight(torch.float32)
            out.append({"module": name, "relative_change": float(d.norm() / w.norm().clamp_min(1e-9)), "delta_norm": float(d.norm())})
    return out


def memory_bytes(model: nn.Module) -> int:
    """Bytes held by parameters + buffers (shows the 4-bit saving)."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total
