"""Statistics and chart data for a single weight tensor."""

from __future__ import annotations

import math

import numpy as np

try:  # optional Rust extension (rust/model_viz_core): parallel, zero-copy, full-tensor stats
    import model_viz_core as _core
except ImportError:
    _core = None

BACKEND = "rust" if _core else "numpy"
RUST_DTYPES = {"F64", "F32", "F16", "BF16", "I64", "I32", "I16", "I8", "U64", "U32", "U16", "U8", "BOOL", "F8_E4M3", "F8_E5M2"}

HIST_BINS = 48
HEATMAP_MAX = 128      # max cells per side
PROFILE_POINTS = 400   # max points for 1-D tensors


def _block_rms(m: np.ndarray) -> dict:
    """Downsample a 2-D matrix into <= HEATMAP_MAX x HEATMAP_MAX cells of RMS magnitude."""
    rows, cols = m.shape
    rs, cs = math.ceil(rows / HEATMAP_MAX), math.ceil(cols / HEATMAP_MAX)
    R, C = math.ceil(rows / rs), math.ceil(cols / cs)
    sq = np.full((R * rs, C * cs), np.nan, np.float32)
    sq[:rows, :cols] = np.where(np.isfinite(m), np.square(m, dtype=np.float32), np.nan)   # NaN/inf ignored, like Rust
    with np.errstate(invalid="ignore"):
        cells = np.sqrt(np.nanmean(sq.reshape(R, rs, C, cs), axis=(1, 3)))
    return {
        "rows": R, "cols": C, "row_step": rs, "col_step": cs,
        "src_rows": rows, "src_cols": cols,
        "values": np.nan_to_num(cells).ravel().tolist(),
    }


def _profile(flat: np.ndarray) -> dict:
    n = flat.size
    step = max(1, math.ceil(n / PROFILE_POINTS))
    k = math.ceil(n / step)
    pad = np.full(k * step, np.nan, np.float32)
    pad[:n] = flat
    b = pad.reshape(k, step)
    return {
        "step": step, "n": n,
        "mean": np.nanmean(b, axis=1).tolist(),
        "min": np.nanmin(b, axis=1).tolist(),
        "max": np.nanmax(b, axis=1).tolist(),
    }


def tensor_stats(arr: np.ndarray, full_shape: tuple[int, ...], sampled: bool) -> dict:
    x = np.asarray(arr, np.float32)
    flat = x.reshape(-1)
    finite_mask = np.isfinite(flat)
    finite = flat if finite_mask.all() else flat[finite_mask]
    n = int(finite.size)

    out = {
        "backend": "numpy",
        "shape": list(full_shape),
        "loaded_shape": list(x.shape),
        "sampled": sampled,
        "count": int(flat.size),
        "nonfinite": int(flat.size - n),
    }
    if n == 0:
        return out

    f64 = finite.astype(np.float64)
    out.update(
        mean=float(f64.mean()), std=float(f64.std()),
        min=float(finite.min()), max=float(finite.max()),
        abs_mean=float(np.abs(f64).mean()),
        zeros_pct=float((finite == 0).mean() * 100),
    )

    # Histogram over the 0.1-99.9 percentile range so a few outliers don't squash it.
    sample = finite if n <= 1_000_000 else finite[np.random.default_rng(0).integers(0, n, 1_000_000)]
    lo, hi = (float(v) for v in np.percentile(sample, [0.1, 99.9]))
    if lo == hi:
        lo, hi = out["min"], out["max"]
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    counts, edges = np.histogram(finite, bins=HIST_BINS, range=(lo, hi))
    out["histogram"] = {
        "counts": counts.tolist(), "edges": edges.tolist(),
        "below": int((finite < lo).sum()), "above": int((finite > hi).sum()),
    }

    if x.ndim >= 2:
        out["heatmap"] = _block_rms(x.reshape(x.shape[0], -1))
    else:
        out["profile"] = _profile(flat)
    return out


# MXFP4: 4-bit floats (E2M1: sign, 2-bit exponent, 1-bit mantissa), two per byte, one shared power-of-two
# scale (E8M0, bias 127) per block of 32 values. Used by compressed-tensors ("mxfp4-pack-quantized":
# <w>.weight_packed + <w>.weight_scale, e.g. Kimi) and by gpt-oss (<w>_blocks [..., G, 16] + <w>_scales [..., G]).
_FP4_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)


def _mxfp4_pair(src, name: str):
    """(scale tensor name) when `name` is the packed half of an MXFP4 weight, else None."""
    if src.tensors[name].dtype != "U8":
        return None
    for packed_suffix, scale_suffix in ((".weight_packed", ".weight_scale"), ("_blocks", "_scales")):
        if name.endswith(packed_suffix):
            scale = name[: -len(packed_suffix)] + scale_suffix
            if scale in src.tensors and src.tensors[scale].dtype == "U8":
                return scale
    return None


def mxfp4_dequant(packed: np.ndarray, scales: np.ndarray, rows: int) -> np.ndarray:
    """packed: uint8 [rows, cols/2], scales: uint8 [rows, cols/32] -> float32 [rows, cols].
    Low nibble first. (Statistics and the histogram don't depend on the nibble order; the heatmap does.)"""
    p = packed.reshape(rows, -1)
    vals = np.empty((rows, p.shape[1] * 2), np.float32)
    vals[:, 0::2] = _FP4_E2M1[p & 0x0F]
    vals[:, 1::2] = _FP4_E2M1[p >> 4]
    s = np.ldexp(np.float32(1.0), scales.reshape(rows, -1).astype(np.int32) - 127).astype(np.float32)
    return (vals.reshape(rows, s.shape[1], -1) * s[:, :, None]).reshape(rows, -1)


def source_stats(src, name: str, max_bytes: int) -> dict:
    """Stats for one tensor of a model source, using Rust when available.

    Local safetensors + Rust: the file is memory-mapped and the WHOLE tensor is
    analysed, however large. Remote / other sources fall back to a row sample.
    MXFP4-packed weights are decoded with their scales, so the stats are of the real weights."""
    meta = src.tensors[name]
    scale_name = _mxfp4_pair(src, name)
    if scale_name:
        shp = tuple(meta.shape)
        raw_p, shape_p, sampled = src.read_raw(name, max_bytes)          # leading slices of the first dimension
        raw_s, _, _ = src.read_raw(scale_name, max_bytes)
        if name.endswith("_blocks"):                                       # gpt-oss: [..., groups, 16]
            per_row_p, per_row_s = shp[-2] * shp[-1], shp[-2]
            total_rows = int(np.prod(shp[:-2]))
            n_rows = shape_p[0] * int(np.prod(shp[1:-2]))
        else:                                                              # compressed-tensors: [..., cols / 2]
            per_row_p, per_row_s = shp[-1], src.tensors[scale_name].shape[-1]
            total_rows = int(np.prod(shp[:-1]))
            n_rows = shape_p[0] * int(np.prod(shp[1:-1]))
        packed = np.frombuffer(raw_p, np.uint8)[: n_rows * per_row_p]
        scales = np.frombuffer(raw_s, np.uint8)[: n_rows * per_row_s]
        n_rows = min(n_rows, scales.size // max(1, per_row_s))
        arr = mxfp4_dequant(packed[: n_rows * per_row_p], scales, n_rows)
        full = (total_rows, per_row_p * 2)
        out = tensor_stats(arr, full, sampled or n_rows < total_rows)
        out["decoded"] = (f"MXFP4: decoded from the packed 4-bit values and their per-32 scales "
                          f"({scale_name.rsplit('.', 1)[-1]}); these are the real weights")
        out["logical_shape"] = list(full)
        return out
    if _core is not None and meta.dtype in RUST_DTYPES and src.byte_source:
        loc = src.raw_location(name)
        if loc:
            path, offset, nbytes = loc
            return _core.stats_file(path, offset, nbytes, meta.dtype, list(meta.shape), HIST_BINS, HEATMAP_MAX, PROFILE_POINTS)
        raw, shape, sampled = src.read_raw(name, max_bytes)
        return _core.stats_bytes(raw, meta.dtype, list(shape), list(meta.shape), sampled, HIST_BINS, HEATMAP_MAX, PROFILE_POINTS)
    arr, sampled = src.load(name, max_bytes)
    return tensor_stats(arr, meta.shape, sampled)
