"""Whole-model operations that stream ONE TENSOR AT A TIME, so memory stays at
about the size of the largest tensor however big the model is:

  * diff_models   compare two checkpoints tensor by tensor (how much changed, where)
  * merge_lora    bake a LoRA / QLoRA adapter into the base weights -> new safetensors
  * blend_models  combine fine-tuned models: linear, task arithmetic, SLERP, TIES
  * export_gguf   write a GGUF file (F16 / Q8_0 / Q4_0) that llama.cpp / Ollama can run

The number crunching runs in the Rust core (rust/model_viz_core: parallel,
memory-mapped) when it is installed, and in numpy otherwise; results are the same.
Outputs go to the external SSD (MODELS_ROOT/merged, MODELS_ROOT/gguf).
"""

from __future__ import annotations

import json
import math
import mmap
import re
import shutil
import struct
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np

from model_viz.formats.loaders import DTYPE_BYTES, LocalSafetensors, ModelSource, decode, open_source
from model_viz.core.storage import MODELS_ROOT

try:
    import model_viz_core as _core
    if not hasattr(_core, "diff_files"):      # older build without these functions
        _core = None
except ImportError:
    _core = None

BACKEND = "rust" if _core else "numpy"
MERGED_ROOT = MODELS_ROOT / "merged"
GGUF_ROOT = MODELS_ROOT / "gguf"
_COPY_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "tokenizer.model", "vocab.json", "merges.txt", "chat_template.jinja",
               "added_tokens.json")


class OpsError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Background tasks (long operations report progress to the UI)
# ---------------------------------------------------------------------------
_tasks: dict[str, dict] = {}


def start_task(kind: str, fn, **kwargs) -> dict:
    tid = uuid.uuid4().hex[:10]
    task = {"id": tid, "kind": kind, "status": "running", "progress": 0.0, "message": "starting…",
            "result": None, "error": None, "started": time.time(), "finished": None, "backend": BACKEND}
    _tasks[tid] = task

    def progress(frac: float, msg: str):
        task["progress"], task["message"] = round(float(frac), 4), msg

    def run():
        try:
            task["result"] = fn(progress=progress, **kwargs)
            task["status"], task["progress"], task["message"] = "completed", 1.0, "done"
        except OpsError as e:
            task["status"], task["error"] = "failed", str(e)
        except Exception as e:
            task["status"], task["error"] = "failed", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        task["finished"] = time.time()

    threading.Thread(target=run, daemon=True, name=f"ops-{kind}").start()
    return task


def get_task(tid: str) -> dict:
    if tid not in _tasks:
        raise OpsError("no such task")
    return _tasks[tid]


# ---------------------------------------------------------------------------
# Reading / writing tensors
# ---------------------------------------------------------------------------
def local_source(spec: str, progress=None) -> LocalSafetensors:
    """A local safetensors folder for `spec`. Hub repos are downloaded (to the SSD cache) first."""
    p = Path(spec).expanduser()
    if p.exists():
        src = open_source(str(p))
        if not isinstance(src, LocalSafetensors):
            raise OpsError(f"{spec}: needs safetensors weights (this is a {src.kind} checkpoint)")
        return src
    from model_viz.core.downloads import ensure_downloaded
    if progress:
        progress(0.0, f"downloading {spec} to the SSD (once; cancel from the download bar)…")
    path = ensure_downloaded(spec, f"Model operation: {spec}")
    return LocalSafetensors(Path(path))


class _Reader:
    """mmap-backed raw tensor bytes for a LocalSafetensors source."""

    def __init__(self, src: LocalSafetensors):
        self.src = src
        self._maps = {}

    def raw(self, name: str) -> bytes:
        path, off, n = self.src.raw_location(name)
        if path not in self._maps:
            f = open(path, "rb")
            self._maps[path] = (f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        return self._maps[path][1][off: off + n]

    def array(self, name: str) -> np.ndarray:
        m = self.src.tensors[name]
        return decode(self.raw(name), m.dtype).reshape(m.shape)

    def close(self):
        for f, mm in self._maps.values():
            mm.close()
            f.close()


def _encode(arr: np.ndarray, dtype: str) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if dtype == "F32":
        return a.tobytes()
    if dtype == "F16":
        return a.astype(np.float16).tobytes()
    if dtype == "BF16":   # round to nearest even
        u = a.view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()
    raise OpsError(f"can't write dtype {dtype}")


class SafetensorsStreamWriter:
    """Writes a .safetensors file tensor by tensor (header first, since sizes are known)."""

    def __init__(self, path: Path, entries: list[tuple[str, str, list[int]]], metadata: dict | None = None):
        header, off = {}, 0
        self.order = []
        for name, dtype, shape in entries:
            n = math.prod(shape) * DTYPE_BYTES[dtype]
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + n]}
            self.order.append((name, n))
            off += n
        if metadata:
            header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "wb")
        self.f.write(struct.pack("<Q", len(hb)))
        self.f.write(hb)
        self.i = 0

    def write(self, name: str, data: bytes):
        exp_name, exp_n = self.order[self.i]
        if name != exp_name or len(data) != exp_n:
            raise OpsError(f"writer got {name} ({len(data)} bytes), expected {exp_name} ({exp_n} bytes)")
        self.f.write(data)
        self.i += 1

    def close(self):
        self.f.close()
        if self.i != len(self.order):
            raise OpsError("not every tensor was written")


def _copy_side_files(src_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in _COPY_FILES:
        f = src_dir / fname
        if f.exists():
            shutil.copy2(f, out_dir / fname)


def _out_dir(root: Path, label: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in (label or "model"))[:50].strip("-") or "model"
    return root / f"{time.strftime('%Y%m%d-%H%M%S')}-{safe}"


# ---------------------------------------------------------------------------
# 1. Diff two models
# ---------------------------------------------------------------------------
_PREFIXES = ("model.", "transformer.", "language_model.model.", "model.language_model.")


def _canon(name: str) -> str:
    for p in _PREFIXES:
        if name.startswith(p):
            return name[len(p):]
    return name


def _match(a: dict, b: dict) -> list[tuple[str, str]]:
    pairs = [(n, n) for n in a if n in b]
    if len(pairs) < 0.5 * min(len(a), len(b)):     # different prefixes (e.g. GPT-2 h.* vs transformer.h.*)
        cb = {_canon(n): n for n in b}
        pairs = [(n, cb[_canon(n)]) for n in a if _canon(n) in cb]
    return pairs


def _diff_one(ra, rb, sa: ModelSource, sb: ModelSource, na: str, nb: str, heat: int = 128) -> dict:
    ma, mb = sa.tensors[na], sb.tensors[nb]
    if _core is not None and ma.dtype in DTYPE_BYTES and mb.dtype in DTYPE_BYTES:
        if isinstance(sa, LocalSafetensors) and isinstance(sb, LocalSafetensors):
            return _core.diff_files(*sa.raw_location(na), ma.dtype, *sb.raw_location(nb), mb.dtype, list(ma.shape), heat)
        return _core.diff_bytes(_bytes(ra, sa, na), ma.dtype, _bytes(rb, sb, nb), mb.dtype, list(ma.shape), heat)
    a = decode(_bytes(ra, sa, na), ma.dtype).astype(np.float64)
    b = decode(_bytes(rb, sb, nb), mb.dtype).astype(np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = np.where(ok, a, 0), np.where(ok, b, 0)
    d = b - a
    na_, nb_, nd = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(d)
    from model_viz.formats.stats import _block_rms
    rows = ma.shape[0] if len(ma.shape) >= 2 else 1
    hm = _block_rms(d.reshape(rows, -1).astype(np.float32))
    return {"norm_a": na_, "norm_b": nb_, "diff_norm": nd,
            "relative_change": nd / na_ if na_ else (math.inf if nd else 0.0),
            "cosine": float(a @ b / (na_ * nb_)) if na_ and nb_ else 1.0,
            "max_abs_diff": float(np.abs(d).max()) if d.size else 0.0, "mean_abs_diff": float(np.abs(d).mean()) if d.size else 0.0,
            "changed_pct": float((d != 0).mean() * 100) if d.size else 0.0, "heatmap": hm, "backend": "numpy"}


def _bytes(reader, src, name) -> bytes:
    if reader is not None:
        return reader.raw(name)
    raw, _, _ = src.read_raw(name, 1 << 62)   # full tensor (remote sources: HTTP range read)
    return raw


def _sources(spec_a: str, spec_b: str, progress=None):
    """Both models as local safetensors: hub repos are downloaded to the SSD once and then
    memory-mapped (fetching every tensor over HTTP on each comparison would be very slow)."""
    return local_source(spec_a, progress), local_source(spec_b, progress)


def diff_models(spec_a: str, spec_b: str, progress=lambda f, m: None) -> dict:
    sa, sb = _sources(spec_a, spec_b, progress)
    from model_viz.core.cache import cache
    key = f"diff:{sa.fingerprint}:{sb.fingerprint}"
    hit = cache.get_json(key)
    if hit:
        hit["cached"] = True
        return hit
    result = _diff_models(sa, sb, progress)
    cache.set_json(key, result)
    return result


def _diff_models(sa, sb, progress) -> dict:
    ra = _Reader(sa) if isinstance(sa, LocalSafetensors) else None
    rb = _Reader(sb) if isinstance(sb, LocalSafetensors) else None
    pairs = _match(sa.tensors, sb.tensors)
    if not pairs:
        raise OpsError("the two models have no tensors in common")
    total = sum(sa.tensors[a].nbytes for a, _ in pairs) or 1
    done, rows, mismatched = 0, [], []
    t0 = time.time()
    for na, nb in pairs:
        ma, mb = sa.tensors[na], sb.tensors[nb]
        if ma.shape != mb.shape:
            mismatched.append({"tensor": na, "shape_a": list(ma.shape), "shape_b": list(mb.shape)})
            continue
        d = _diff_one(ra, rb, sa, sb, na, nb, heat=8)
        d.pop("heatmap", None)
        rows.append({"tensor": na, "tensor_b": nb, "shape": list(ma.shape), "dtype_a": ma.dtype, "dtype_b": mb.dtype, "params": ma.numel, **d})
        done += ma.nbytes
        progress(done / total, f"compared {len(rows)}/{len(pairs)} tensors")
    for r in (ra, rb):
        if r:
            r.close()
    names_b = {b for _, b in pairs}
    by_layer: dict = {}
    for r in rows:
        m = re.search(r"\.(\d+)\.", r["tensor"])
        k = int(m.group(1)) if m else -1
        e = by_layer.setdefault(k, {"layer": k, "diff_sq": 0.0, "norm_sq": 0.0, "params": 0, "changed_params": 0.0})
        e["diff_sq"] += r["diff_norm"] ** 2
        e["norm_sq"] += r["norm_a"] ** 2
        e["params"] += r["params"]
        e["changed_params"] += r["params"] * r["changed_pct"] / 100
    layers = []
    for k in sorted(by_layer):
        e = by_layer[k]
        layers.append({"layer": k, "relative_change": math.sqrt(e["diff_sq"]) / math.sqrt(e["norm_sq"]) if e["norm_sq"] else 0.0,
                       "changed_pct": 100 * e["changed_params"] / max(1, e["params"]), "params": e["params"]})
    tot_d = math.sqrt(sum(r["diff_norm"] ** 2 for r in rows))
    tot_n = math.sqrt(sum(r["norm_a"] ** 2 for r in rows))
    return {
        "a": sa.label, "b": sb.label, "backend": BACKEND, "seconds": round(time.time() - t0, 2),
        "summary": {
            "tensors_compared": len(rows), "tensors_changed": sum(r["diff_norm"] > 0 for r in rows),
            "only_in_a": sorted(set(sa.tensors) - {a for a, _ in pairs})[:200],
            "only_in_b": sorted(set(sb.tensors) - names_b)[:200],
            "shape_mismatch": mismatched, "relative_change": tot_d / tot_n if tot_n else 0.0,
            "params_changed_pct": 100 * sum(r["params"] * r["changed_pct"] / 100 for r in rows) / max(1, sum(r["params"] for r in rows)),
        },
        "layers": layers,
        "tensors": sorted(rows, key=lambda r: -r["relative_change"]),
    }


def diff_tensor(spec_a: str, spec_b: str, name_a: str, name_b: str | None = None) -> dict:
    sa, sb = _sources(spec_a, spec_b)
    nb = name_b or name_a
    if name_a not in sa.tensors or nb not in sb.tensors:
        raise OpsError("tensor not found in both models")
    if sa.tensors[name_a].shape != sb.tensors[nb].shape:
        raise OpsError("the tensor has different shapes in the two models")
    ra = _Reader(sa) if isinstance(sa, LocalSafetensors) else None
    rb = _Reader(sb) if isinstance(sb, LocalSafetensors) else None
    try:
        d = _diff_one(ra, rb, sa, sb, name_a, nb, heat=128)
    finally:
        for r in (ra, rb):
            if r:
                r.close()
    d.update(tensor=name_a, shape=list(sa.tensors[name_a].shape))
    return d


# ---------------------------------------------------------------------------
# 2a. Merge a LoRA / QLoRA adapter into its base, streaming
# ---------------------------------------------------------------------------
def _load_adapter(adapter_dir: Path):
    from safetensors.numpy import load_file
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    mods: dict = {}
    for k, v in tensors.items():
        m = re.match(r"^base_model\.model\.(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$", k)
        if m:
            mods.setdefault(m.group(1), {})[m.group(2)] = v.astype(np.float32)
    return cfg, mods, scale, bool(cfg.get("fan_in_fan_out"))


def merge_lora(base_spec: str, adapter_dir: str, out_dir: str | None = None, progress=lambda f, m: None) -> dict:
    base = local_source(base_spec, progress)
    adir = Path(adapter_dir)
    if not (adir / "adapter_config.json").exists():
        raise OpsError(f"{adapter_dir} has no adapter_config.json")
    cfg, mods, scale, fifo = _load_adapter(adir)
    targets = {}
    for mod, ab in mods.items():
        name = next((n for n in (f"{mod}.weight", f"{mod}.base_layer.weight") if n in base.tensors), None)
        if name is None:
            raise OpsError(f"adapter module {mod} has no matching weight in the base model")
        if "A" not in ab or "B" not in ab:
            raise OpsError(f"adapter module {mod} is missing lora_A or lora_B")
        targets[name] = ab
    out = Path(out_dir) if out_dir else _out_dir(MERGED_ROOT, Path(adapter_dir).parent.name + "-merged")
    entries = [(n, m.dtype if m.dtype in ("F32", "F16", "BF16") else m.dtype, list(m.shape)) for n, m in base.tensors.items()]
    reader = _Reader(base)
    w = SafetensorsStreamWriter(out / "model.safetensors", entries, {"format": "pt", "merged_adapter": str(adapter_dir)})
    total = sum(m.nbytes for m in base.tensors.values()) or 1
    done, t0 = 0, time.time()
    for name, dtype, shape in entries:
        raw = reader.raw(name)
        if name in targets:
            A, B = targets[name]["A"], targets[name]["B"]
            o, i = shape
            if fifo:      # GPT-2 Conv1D stores W as [in, out]: W + (B·A)^T
                A, B = B.T.copy(), A.T.copy()
            r = A.shape[0]
            if A.shape[1] != i or B.shape[0] != o:
                raise OpsError(f"{name}: adapter shape {B.shape}x{A.shape} doesn't fit weight {shape}")
            if _core is not None and dtype in ("F32", "F16", "BF16"):
                raw = _core.lora_merge(raw, dtype, o, i, A.tobytes(), B.tobytes(), r, scale, dtype)
            else:
                raw = _encode(decode(raw, dtype).reshape(o, i) + scale * (B @ A), dtype)
        w.write(name, bytes(raw))
        done += base.tensors[name].nbytes
        progress(done / total, f"merged {name}" if name in targets else f"copied {name}")
    w.close()
    reader.close()
    _copy_side_files(base.root, out)
    return {"path": str(out), "merged_modules": len(targets), "tensors": len(entries),
            "seconds": round(time.time() - t0, 2), "backend": BACKEND}


# ---------------------------------------------------------------------------
# 2b. Blend models
# ---------------------------------------------------------------------------
METHODS = {
    "linear": "Weighted average of the models' weights",
    "task_arithmetic": "Base + weighted sum of each model's changes from the base",
    "slerp": "Spherical interpolation between two models (t = 0 → first, 1 → second)",
    "ties": "TIES: keep each model's largest changes (density), resolve sign conflicts, average the agreeing ones",
}


def _np_blend(arrs, method, weights, base, density, t):
    w = [float(x) for x in (weights or [1.0] * len(arrs))]
    if method == "linear":
        return sum(wi * a for wi, a in zip(w, arrs))
    if method == "task_arithmetic":
        return base + sum(wi * (a - base) for wi, a in zip(w, arrs))
    if method == "slerp":
        a, b = arrs
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        cos = float(np.clip((a.ravel() @ b.ravel()) / (na * nb), -1, 1)) if na and nb else 1.0
        om = math.acos(cos)
        if abs(om) < 1e-4:
            return (1 - t) * a + t * b
        return (math.sin((1 - t) * om) / math.sin(om)) * a + (math.sin(t * om) / math.sin(om)) * b
    if method == "ties":
        tvs = []
        for a in arrs:
            d = a - base
            thr = np.quantile(np.abs(d).ravel()[:: max(1, d.size // 1_000_000)], 1 - density)
            tvs.append(np.where((np.abs(d) >= thr) & (d != 0), d, 0))
        sign = np.sign(sum(wi * tv for wi, tv in zip(w, tvs)))
        num = sum(wi * np.where((tv != 0) & (np.sign(tv) == sign), tv, 0) for wi, tv in zip(w, tvs))
        den = sum(wi * ((tv != 0) & (np.sign(tv) == sign)) for wi, tv in zip(w, tvs))
        return base + np.where(den > 0, num / np.maximum(den, 1e-12), 0)
    raise OpsError(f"unknown method {method}")


def blend_models(specs: list[str], method: str, weights: list[float] | None = None, base_spec: str | None = None,
                 density: float = 0.2, t: float = 0.5, out_dtype: str = "BF16", label: str = "blend",
                 progress=lambda f, m: None) -> dict:
    if method not in METHODS:
        raise OpsError(f"method must be one of {', '.join(METHODS)}")
    if len(specs) < 2:
        raise OpsError("give at least two models")
    if method == "slerp" and len(specs) != 2:
        raise OpsError("SLERP blends exactly two models")
    if method in ("task_arithmetic", "ties") and not base_spec:
        raise OpsError(f"{method} needs the base model the others were fine-tuned from")
    if out_dtype not in ("F32", "F16", "BF16"):
        raise OpsError("output dtype must be F32, F16 or BF16")
    weights = weights or [1.0 / len(specs)] * len(specs)
    if len(weights) != len(specs):
        raise OpsError("give one weight per model")
    srcs = [local_source(s, progress) for s in specs]
    base = local_source(base_spec, progress) if base_spec else None
    names = list(srcs[0].tensors)
    for s in srcs[1:] + ([base] if base else []):
        missing = [n for n in names if n not in s.tensors or s.tensors[n].shape != srcs[0].tensors[n].shape]
        if missing:
            raise OpsError(f"{s.label} doesn't match the first model's architecture (e.g. {missing[0]})")
    readers = [_Reader(s) for s in srcs]
    breader = _Reader(base) if base else None
    out = _out_dir(MERGED_ROOT, label)
    entries = [(n, out_dtype if srcs[0].tensors[n].dtype in ("F32", "F16", "BF16") else srcs[0].tensors[n].dtype,
                list(srcs[0].tensors[n].shape)) for n in names]
    w = SafetensorsStreamWriter(out / "model.safetensors", entries, {"format": "pt", "blend": method, "models": ",".join(specs)})
    total, done, t0 = sum(srcs[0].tensors[n].nbytes for n in names) or 1, 0, time.time()
    for (name, dtype, shape), _ in zip(entries, names):
        metas = [s.tensors[name] for s in srcs]
        if dtype not in ("F32", "F16", "BF16"):          # integer buffers etc.: take the first model's
            w.write(name, bytes(readers[0].raw(name)))
        elif _core is not None:
            w.write(name, _core.blend([bytes(r.raw(name)) for r in readers], [m.dtype for m in metas], dtype, method,
                                      [float(x) for x in weights], bytes(breader.raw(name)) if breader else None,
                                      base.tensors[name].dtype if base else None, float(density), float(t)))
        else:
            arrs = [r.array(name).astype(np.float32) for r in readers]
            b = breader.array(name).astype(np.float32) if breader else None
            w.write(name, _encode(_np_blend(arrs, method, weights, b, density, t), dtype))
        done += metas[0].nbytes
        progress(done / total, f"blended {name}")
    w.close()
    for r in readers + ([breader] if breader else []):
        r.close()
    _copy_side_files(srcs[0].root, out)
    (out / "blend.json").write_text(json.dumps({"method": method, "models": specs, "weights": weights, "base": base_spec,
                                                "density": density, "t": t}, indent=1))
    return {"path": str(out), "tensors": len(entries), "seconds": round(time.time() - t0, 2), "backend": BACKEND}


# ---------------------------------------------------------------------------
# 3. GGUF export (llama.cpp / Ollama)
# ---------------------------------------------------------------------------
# GGUF export is done by llama.cpp's own converter (convert_hf_to_gguf.py), which knows every architecture
# llama.cpp supports; other quantisation types come from llama.cpp's llama-quantize. Nothing here is per model.
CONVERTER_TYPES = ("Q8_0", "F16", "BF16", "F32", "TQ1_0", "TQ2_0")
LLAMA_QUANTS = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q4_0", "Q3_K_M", "Q2_K", "Q4_K_S", "Q5_K_S", "IQ4_XS", "Q4_1", "Q5_0", "Q5_1")
TOOLS_ROOT = MODELS_ROOT / "tools"


def llama_converter() -> Path | None:
    """llama.cpp's convert_hf_to_gguf.py: MODEL_VIZ_LLAMA_CONVERT, the copy in <models>/tools, or on PATH."""
    import os
    for c in (os.environ.get("MODEL_VIZ_LLAMA_CONVERT"), TOOLS_ROOT / "llama.cpp" / "convert_hf_to_gguf.py",
              shutil.which("convert_hf_to_gguf.py"), shutil.which("convert-hf-to-gguf")):
        if c and Path(c).exists():
            return Path(c)
    return None


def llama_cpp_tag() -> str | None:
    """The installed llama.cpp's build tag (e.g. b12774), so the converter matches llama-quantize."""
    import re
    import subprocess
    exe = shutil.which("llama-cli") or shutil.which("llama-quantize")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=20)
        m = re.search(r"build (\d+)", out.stdout + out.stderr)
        return f"b{m.group(1)}" if m else None
    except Exception:
        return None


def fetch_llama_converter(tag: str | None = None) -> dict:
    """Get llama.cpp's converter (convert_hf_to_gguf.py + gguf-py) from the official repository into
    <models>/tools/llama.cpp, pinned to the installed llama.cpp's build when there is one."""
    import subprocess
    tag = tag or llama_cpp_tag() or "master"
    dest = TOOLS_ROOT / "llama.cpp"
    if dest.exists():
        shutil.rmtree(dest)
    TOOLS_ROOT.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/ggml-org/llama.cpp"
    steps = [["git", "clone", "--depth", "1", "--branch", tag, "--filter=blob:none", "--sparse", url, str(dest)],
             ["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", "/convert_hf_to_gguf.py", "/gguf-py/"]]
    for cmd in steps:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise OpsError(f"couldn't get llama.cpp's converter ({' '.join(cmd[:3])}): {(r.stderr or r.stdout).strip()[-300:]}")
    if not (dest / "convert_hf_to_gguf.py").exists():
        raise OpsError("the llama.cpp checkout has no convert_hf_to_gguf.py")
    return {"path": str(dest / "convert_hf_to_gguf.py"), "tag": tag}


def export_gguf(spec: str, quant: str = "Q8_0", label: str | None = None, progress=lambda f, m: None) -> dict:
    """HF model -> GGUF with llama.cpp's converter (+ llama-quantize for types the converter doesn't write)."""
    import re
    import subprocess
    import sys
    quant = quant.upper()
    if quant not in CONVERTER_TYPES and quant not in LLAMA_QUANTS:
        raise OpsError(f"unknown quantisation {quant}")
    conv = llama_converter()
    if conv is None:
        raise OpsError("GGUF export uses llama.cpp's converter (it supports every architecture llama.cpp runs). "
                       "Get it with the 'Get llama.cpp's converter' button or `make llama-cpp`.")
    qexe = shutil.which("llama-quantize")
    if quant not in CONVERTER_TYPES and not qexe:
        raise OpsError(f"{quant} needs llama.cpp's llama-quantize (brew install llama.cpp); "
                       f"{', '.join(CONVERTER_TYPES)} work without it")
    src = local_source(spec, progress)
    out_dir = _out_dir(GGUF_ROOT, label or Path(src.root).name)
    out_dir.mkdir(parents=True, exist_ok=True)
    first = quant if quant in CONVERTER_TYPES else "F16"
    path = out_dir / f"{(label or 'model')}-{first}.gguf"
    t0 = time.time()
    progress(0.02, "llama.cpp converter: reading the model…")
    proc = subprocess.Popen([sys.executable, str(conv), str(src.root), "--outfile", str(path), "--outtype", first.lower()],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    span = 0.9 if quant in CONVERTER_TYPES else 0.55
    for line in proc.stdout:
        tail = (tail + [line.strip()])[-20:]
        m = re.search(r"(\d{1,3})%\|", line)
        if m:
            progress(0.05 + span * int(m.group(1)) / 100, f"llama.cpp converter: writing {m.group(1)}%")
    if proc.wait() != 0:
        shutil.rmtree(out_dir, ignore_errors=True)
        err = next((t for t in reversed(tail) if "Error" in t or "error" in t), tail[-1] if tail else "failed")
        raise OpsError(f"llama.cpp's converter failed: {err[:300]}")
    if quant not in CONVERTER_TYPES:
        final = out_dir / f"{(label or 'model')}-{quant}.gguf"
        progress(0.65, f"llama-quantize → {quant} (this takes a while for big models)…")
        r = subprocess.run([qexe, str(path), str(final), quant], capture_output=True, text=True, timeout=6 * 3600)
        path.unlink(missing_ok=True)
        if r.returncode != 0:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise OpsError(f"llama-quantize failed: {((r.stderr or r.stdout).strip().splitlines() or [str(r.returncode)])[-1]}")
        path = final
    progress(1.0, "done")
    return {"path": str(path), "quant": quant, "size_bytes": path.stat().st_size, "seconds": round(time.time() - t0, 2),
            "source_dir": str(src.root), "converter": f"llama.cpp convert_hf_to_gguf ({conv})",
            "quantizer": "llama-quantize" if quant not in CONVERTER_TYPES else "llama.cpp converter",
            "run": f'llama-cli -m "{path}" -p "Hello"',
            "ollama": f'printf \'FROM "{path}"\\n\' > Modelfile && ollama create my-model -f Modelfile'}


def run_gguf(path: str, prompt: str, n_tokens: int = 40, source_dir: str | None = None) -> dict:
    """Generate with llama.cpp (if installed) to prove the exported file works. With `source_dir`,
    the prompt is wrapped in the model's chat template (as the model was trained)."""
    import subprocess
    exe = shutil.which("llama-completion") or shutil.which("llama-simple")
    if not exe:
        raise OpsError("llama.cpp isn't installed (brew install llama.cpp)")
    p = Path(path).resolve()
    if p.suffix != ".gguf" or not p.exists() or not p.is_relative_to(GGUF_ROOT.resolve()):
        raise OpsError("pick a GGUF file exported by this app")
    prompt = (prompt or "").strip()[:2000] or "Hello"
    if source_dir:
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(source_dir)
        if getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    n = max(1, min(int(n_tokens), 200))
    args = [exe, "-m", str(p), "-p", prompt, "-n", str(n), "--temp", "0", "--no-display-prompt"] if exe.endswith("completion") \
        else [exe, "-m", str(p), "-n", str(n), prompt]
    if exe.endswith("completion"):
        args += ["-no-cnv"]
    r = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise OpsError(f"llama.cpp failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}")
    return {"output": r.stdout.strip().removesuffix("[end of text]").strip(), "binary": Path(exe).name}
