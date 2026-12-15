//! Fast tensor statistics for modelViz-llm.
//!
//! The Python server calls these instead of numpy when the extension is installed:
//!   * `stats_file`  memory-maps a local weight file and reads the tensor in place,
//!                   so even multi-GB tensors get full statistics (no sampling);
//!   * `stats_bytes` works on bytes the server already fetched (e.g. HTTP range reads).
//!
//! Values are decoded on the fly (f32/f16/bf16/f64/ints/fp8) without making a float
//! copy, and every pass runs in parallel across cores with rayon. The output dict has
//! exactly the keys the numpy implementation (stats.py) produces.

use half::{bf16, f16};
use memmap2::Mmap;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use std::fs::File;

#[derive(Clone, Copy)]
enum DType { F64, F32, F16, BF16, I64, I32, I16, I8, U64, U32, U16, U8, Bool, F8E4M3, F8E5M2 }

impl DType {
    fn parse(s: &str) -> PyResult<Self> {
        Ok(match s {
            "F64" => DType::F64, "F32" => DType::F32, "F16" => DType::F16, "BF16" => DType::BF16,
            "I64" => DType::I64, "I32" => DType::I32, "I16" => DType::I16, "I8" => DType::I8,
            "U64" => DType::U64, "U32" => DType::U32, "U16" => DType::U16, "U8" => DType::U8,
            "BOOL" => DType::Bool, "F8_E4M3" => DType::F8E4M3, "F8_E5M2" => DType::F8E5M2,
            _ => return Err(PyValueError::new_err(format!("unsupported dtype {s}"))),
        })
    }
    fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 | DType::U64 => 8,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
            _ => 1,
        }
    }
}

#[inline]
fn f8_e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 0x7) as f32;
    if exp == 0xF && (b & 0x7) == 0x7 {
        return f32::NAN;
    }
    if exp == 0 { sign * (man / 8.0) * 2f32.powi(-6) } else { sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7) }
}

macro_rules! le {
    ($t:ty, $buf:expr, $i:expr, $n:expr) => {
        <$t>::from_le_bytes(<[u8; $n]>::try_from(&$buf[$i * $n..$i * $n + $n]).unwrap())
    };
}

#[inline]
fn get(buf: &[u8], i: usize, dt: DType) -> f32 {
    match dt {
        DType::F32 => le!(f32, buf, i, 4),
        DType::F16 => f16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]).to_f32(),
        DType::BF16 => bf16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]).to_f32(),
        DType::F64 => le!(f64, buf, i, 8) as f32,
        DType::I64 => le!(i64, buf, i, 8) as f32,
        DType::I32 => le!(i32, buf, i, 4) as f32,
        DType::I16 => le!(i16, buf, i, 2) as f32,
        DType::U64 => le!(u64, buf, i, 8) as f32,
        DType::U32 => le!(u32, buf, i, 4) as f32,
        DType::U16 => le!(u16, buf, i, 2) as f32,
        DType::I8 => buf[i] as i8 as f32,
        DType::U8 | DType::Bool => buf[i] as f32,
        DType::F8E4M3 => f8_e4m3(buf[i]),
        DType::F8E5M2 => f16::from_bits((buf[i] as u16) << 8).to_f32(),
    }
}

#[derive(Clone, Copy)]
struct Acc { n: u64, nonfinite: u64, sum: f64, sumsq: f64, abs: f64, zeros: u64, min: f32, max: f32 }

impl Acc {
    fn new() -> Self { Acc { n: 0, nonfinite: 0, sum: 0.0, sumsq: 0.0, abs: 0.0, zeros: 0, min: f32::INFINITY, max: f32::NEG_INFINITY } }
    fn merge(a: Acc, b: Acc) -> Acc {
        Acc { n: a.n + b.n, nonfinite: a.nonfinite + b.nonfinite, sum: a.sum + b.sum, sumsq: a.sumsq + b.sumsq,
              abs: a.abs + b.abs, zeros: a.zeros + b.zeros, min: a.min.min(b.min), max: a.max.max(b.max) }
    }
}

struct Hist { counts: Vec<u64>, edges: Vec<f64>, below: u64, above: u64 }
struct Heat { rows: usize, cols: usize, row_step: usize, col_step: usize, src_rows: usize, src_cols: usize, values: Vec<f64> }
struct Profile { step: usize, n: usize, mean: Vec<f64>, min: Vec<f64>, max: Vec<f64> }
struct Stats { count: u64, acc: Acc, hist: Option<Hist>, heat: Option<Heat>, profile: Option<Profile> }

fn percentile(sample: &mut [f32], q: f64) -> f32 {
    let k = ((sample.len() - 1) as f64 * q).round() as usize;
    let (_, v, _) = sample.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    *v
}

fn compute(buf: &[u8], dt: DType, shape: &[usize], bins: usize, heat_max: usize, profile_points: usize) -> Stats {
    let n = buf.len() / dt.size();
    let acc = (0..n).into_par_iter().with_min_len(1 << 15).fold(Acc::new, |mut a, i| {
        let v = get(buf, i, dt);
        if !v.is_finite() {
            a.nonfinite += 1;
            return a;
        }
        let d = v as f64;
        a.n += 1;
        a.sum += d;
        a.sumsq += d * d;
        a.abs += d.abs();
        if v == 0.0 { a.zeros += 1; }
        a.min = a.min.min(v);
        a.max = a.max.max(v);
        a
    }).reduce(Acc::new, Acc::merge);

    if acc.n == 0 {
        return Stats { count: n as u64, acc, hist: None, heat: None, profile: None };
    }

    // Histogram over the 0.1–99.9 percentile range (from a strided sample of <= 1M values).
    let step = (n / 1_000_000).max(1);
    let mut sample: Vec<f32> = (0..n).into_par_iter().step_by(step).map(|i| get(buf, i, dt)).filter(|v| v.is_finite()).collect();
    let (mut lo, mut hi) = if sample.is_empty() {
        (acc.min as f64, acc.max as f64)   // every sampled value was NaN/inf
    } else {
        (percentile(&mut sample, 0.001) as f64, percentile(&mut sample, 0.999) as f64)
    };
    if lo == hi { lo = acc.min as f64; hi = acc.max as f64; }
    if lo == hi { lo -= 0.5; hi += 0.5; }
    let span = hi - lo;
    let (counts, below, above) = (0..n).into_par_iter().with_min_len(1 << 15).fold(
        || (vec![0u64; bins], 0u64, 0u64),
        |(mut c, mut b, mut a), i| {
            let v = get(buf, i, dt) as f64;
            if v.is_finite() {
                if v < lo { b += 1; } else if v > hi { a += 1; } else {
                    let k = (((v - lo) / span) * bins as f64) as usize;
                    c[k.min(bins - 1)] += 1;
                }
            }
            (c, b, a)
        }).reduce(|| (vec![0u64; bins], 0, 0), |(mut c1, b1, a1), (c2, b2, a2)| {
            for (x, y) in c1.iter_mut().zip(c2) { *x += y; }
            (c1, b1 + b2, a1 + a2)
        });
    let edges = (0..=bins).map(|i| lo + span * i as f64 / bins as f64).collect();
    let hist = Some(Hist { counts, edges, below, above });

    let (mut heat, mut profile) = (None, None);
    if shape.len() >= 2 && shape[0] > 0 {
        // RMS magnitude of blocks, <= heat_max x heat_max cells
        let rows = shape[0].min(n);
        let cols = n / rows;
        let rs = (rows + heat_max - 1) / heat_max;
        let cs = (cols + heat_max - 1) / heat_max;
        let (r_cells, c_cells) = ((rows + rs - 1) / rs, (cols + cs - 1) / cs);
        let values: Vec<f64> = (0..r_cells).into_par_iter().flat_map_iter(|cr| {
            let mut sums = vec![0f64; c_cells];
            let mut cnt = vec![0u64; c_cells];
            for r in cr * rs..((cr + 1) * rs).min(rows) {
                for c in 0..cols {
                    let v = get(buf, r * cols + c, dt) as f64;
                    if v.is_finite() {
                        sums[c / cs] += v * v;
                        cnt[c / cs] += 1;
                    }
                }
            }
            sums.into_iter().zip(cnt).map(|(s, k)| if k > 0 { (s / k as f64).sqrt() } else { 0.0 }).collect::<Vec<_>>()
        }).collect();
        heat = Some(Heat { rows: r_cells, cols: c_cells, row_step: rs, col_step: cs, src_rows: rows, src_cols: cols, values });
    } else {
        let pstep = (n + profile_points - 1) / profile_points;
        let k = (n + pstep - 1) / pstep;
        let parts: Vec<(f64, f64, f64)> = (0..k).into_par_iter().map(|b| {
            let (mut s, mut c, mut mn, mut mx) = (0f64, 0u64, f64::INFINITY, f64::NEG_INFINITY);
            for i in b * pstep..((b + 1) * pstep).min(n) {
                let v = get(buf, i, dt) as f64;
                if v.is_finite() { s += v; c += 1; mn = mn.min(v); mx = mx.max(v); }
            }
            if c == 0 { (0.0, 0.0, 0.0) } else { (s / c as f64, mn, mx) }
        }).collect();
        profile = Some(Profile { step: pstep, n,
            mean: parts.iter().map(|p| p.0).collect(), min: parts.iter().map(|p| p.1).collect(), max: parts.iter().map(|p| p.2).collect() });
    }
    Stats { count: n as u64, acc, hist, heat, profile }
}

fn to_dict(py: Python<'_>, s: Stats, full_shape: Vec<usize>, loaded_shape: Vec<usize>, sampled: bool) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("shape", full_shape)?;
    d.set_item("loaded_shape", loaded_shape)?;
    d.set_item("sampled", sampled)?;
    d.set_item("count", s.count)?;
    d.set_item("nonfinite", s.acc.nonfinite)?;
    d.set_item("backend", "rust")?;
    let a = s.acc;
    if a.n == 0 {
        return Ok(d.unbind());
    }
    let n = a.n as f64;
    let mean = a.sum / n;
    d.set_item("mean", mean)?;
    d.set_item("std", (a.sumsq / n - mean * mean).max(0.0).sqrt())?;
    d.set_item("min", a.min as f64)?;
    d.set_item("max", a.max as f64)?;
    d.set_item("abs_mean", a.abs / n)?;
    d.set_item("zeros_pct", a.zeros as f64 / n * 100.0)?;
    if let Some(h) = s.hist {
        let hd = PyDict::new(py);
        hd.set_item("counts", h.counts)?;
        hd.set_item("edges", h.edges)?;
        hd.set_item("below", h.below)?;
        hd.set_item("above", h.above)?;
        d.set_item("histogram", hd)?;
    }
    if let Some(h) = s.heat {
        let hd = PyDict::new(py);
        hd.set_item("rows", h.rows)?;
        hd.set_item("cols", h.cols)?;
        hd.set_item("row_step", h.row_step)?;
        hd.set_item("col_step", h.col_step)?;
        hd.set_item("src_rows", h.src_rows)?;
        hd.set_item("src_cols", h.src_cols)?;
        hd.set_item("values", h.values)?;
        d.set_item("heatmap", hd)?;
    }
    if let Some(p) = s.profile {
        let pd = PyDict::new(py);
        pd.set_item("step", p.step)?;
        pd.set_item("n", p.n)?;
        pd.set_item("mean", p.mean)?;
        pd.set_item("min", p.min)?;
        pd.set_item("max", p.max)?;
        d.set_item("profile", pd)?;
    }
    Ok(d.unbind())
}

/// Full statistics of a tensor stored at `offset` in a local file (memory-mapped, never copied).
#[pyfunction]
#[pyo3(signature = (path, offset, nbytes, dtype, shape, bins=48, heat=128, profile_points=400))]
fn stats_file(py: Python<'_>, path: &str, offset: u64, nbytes: u64, dtype: &str, shape: Vec<usize>,
              bins: usize, heat: usize, profile_points: usize) -> PyResult<Py<PyDict>> {
    let dt = DType::parse(dtype)?;
    let file = File::open(path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
    // SAFETY: the file is opened read-only and only read; weight files aren't modified while open.
    let map = unsafe { Mmap::map(&file) }.map_err(|e| PyIOError::new_err(e.to_string()))?;
    let (start, end) = (offset as usize, (offset + nbytes) as usize);
    if end > map.len() {
        return Err(PyValueError::new_err("tensor extends past the end of the file"));
    }
    let buf = &map[start..end];
    let s = py.allow_threads(|| compute(buf, dt, &shape, bins.max(1), heat.max(1), profile_points.max(1)));
    to_dict(py, s, shape.clone(), shape, false)
}

/// Statistics of tensor bytes already in memory (`shape` = shape of these bytes).
#[pyfunction]
#[pyo3(signature = (data, dtype, shape, full_shape, sampled, bins=48, heat=128, profile_points=400))]
fn stats_bytes(py: Python<'_>, data: &[u8], dtype: &str, shape: Vec<usize>, full_shape: Vec<usize>, sampled: bool,
               bins: usize, heat: usize, profile_points: usize) -> PyResult<Py<PyDict>> {
    let dt = DType::parse(dtype)?;
    let s = py.allow_threads(|| compute(data, dt, &shape, bins.max(1), heat.max(1), profile_points.max(1)));
    to_dict(py, s, full_shape, shape, sampled)
}


// ===========================================================================
// Writing tensors back out (merge / blend / export)
// ===========================================================================
#[derive(Clone, Copy)]
enum OutType { F32, F16, BF16 }

fn out_type(s: &str) -> PyResult<OutType> {
    Ok(match s { "F32" => OutType::F32, "F16" => OutType::F16, "BF16" => OutType::BF16,
                 _ => return Err(PyValueError::new_err(format!("can't write dtype {s} (use F32, F16 or BF16)"))) })
}
fn out_size(t: OutType) -> usize { match t { OutType::F32 => 4, _ => 2 } }

#[inline]
fn put(out: &mut [u8], i: usize, v: f32, t: OutType) {
    match t {
        OutType::F32 => out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes()),
        OutType::F16 => out[i * 2..i * 2 + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes()),
        OutType::BF16 => out[i * 2..i * 2 + 2].copy_from_slice(&bf16::from_f32(v).to_le_bytes()),
    }
}

/// Fill an output buffer in parallel from f(i), in chunks.
fn par_fill(n: usize, t: OutType, f: impl Fn(usize) -> f32 + Sync) -> Vec<u8> {
    let sz = out_size(t);
    let mut out = vec![0u8; n * sz];
    const CH: usize = 1 << 14;
    out.par_chunks_mut(CH * sz).enumerate().for_each(|(c, chunk)| {
        let base = c * CH;
        for k in 0..chunk.len() / sz {
            put(chunk, k, f(base + k), t);
        }
    });
    out
}

fn f32s(buf: &[u8]) -> Vec<f32> {
    buf.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

// ===========================================================================
// 1. Diff two versions of a tensor
// ===========================================================================
struct DiffAcc { na: f64, nb: f64, nd: f64, dot: f64, max_abs: f64, sum_abs: f64, changed: u64, n: u64 }
impl DiffAcc {
    fn new() -> Self { DiffAcc { na: 0.0, nb: 0.0, nd: 0.0, dot: 0.0, max_abs: 0.0, sum_abs: 0.0, changed: 0, n: 0 } }
    fn merge(a: DiffAcc, b: DiffAcc) -> DiffAcc {
        DiffAcc { na: a.na + b.na, nb: a.nb + b.nb, nd: a.nd + b.nd, dot: a.dot + b.dot, max_abs: a.max_abs.max(b.max_abs),
                  sum_abs: a.sum_abs + b.sum_abs, changed: a.changed + b.changed, n: a.n + b.n }
    }
}

fn diff_core(py: Python<'_>, a: &[u8], da: DType, b: &[u8], db: DType, shape: &[usize], heat_max: usize) -> PyResult<Py<PyDict>> {
    let n = a.len() / da.size();
    if b.len() / db.size() != n {
        return Err(PyValueError::new_err("tensors have different numbers of elements"));
    }
    let rows = if shape.len() >= 2 && shape[0] > 0 { shape[0].min(n) } else { 1 };
    let cols = n / rows.max(1);
    let (rs, cs) = ((rows + heat_max - 1) / heat_max, (cols + heat_max - 1) / heat_max);
    let (rc, cc) = ((rows + rs - 1) / rs, (cols + cs - 1) / cs);
    let (acc, heat) = py.allow_threads(|| {
        let parts: Vec<(DiffAcc, Vec<f64>)> = (0..rc).into_par_iter().map(|cr| {
            let mut acc = DiffAcc::new();
            let mut sums = vec![0f64; cc];
            let mut cnt = vec![0u64; cc];
            for r in cr * rs..((cr + 1) * rs).min(rows) {
                for c in 0..cols {
                    let i = r * cols + c;
                    let (x, y) = (get(a, i, da) as f64, get(b, i, db) as f64);
                    if !x.is_finite() || !y.is_finite() { continue; }
                    let d = y - x;
                    acc.na += x * x; acc.nb += y * y; acc.nd += d * d; acc.dot += x * y;
                    acc.sum_abs += d.abs(); acc.max_abs = acc.max_abs.max(d.abs()); acc.n += 1;
                    if d != 0.0 { acc.changed += 1; }
                    sums[c / cs] += d * d; cnt[c / cs] += 1;
                }
            }
            (acc, sums.into_iter().zip(cnt).map(|(s, k)| if k > 0 { (s / k as f64).sqrt() } else { 0.0 }).collect())
        }).collect();
        let mut acc = DiffAcc::new();
        let mut heat = Vec::with_capacity(rc * cc);
        for (a, h) in parts { acc = DiffAcc::merge(acc, a); heat.extend(h); }
        (acc, heat)
    });
    let d = PyDict::new(py);
    let (na, nb, nd) = (acc.na.sqrt(), acc.nb.sqrt(), acc.nd.sqrt());
    d.set_item("norm_a", na)?;
    d.set_item("norm_b", nb)?;
    d.set_item("diff_norm", nd)?;
    d.set_item("relative_change", if na > 0.0 { nd / na } else if nd > 0.0 { f64::INFINITY } else { 0.0 })?;
    d.set_item("cosine", if na > 0.0 && nb > 0.0 { acc.dot / (na * nb) } else { 1.0 })?;
    d.set_item("max_abs_diff", acc.max_abs)?;
    d.set_item("mean_abs_diff", if acc.n > 0 { acc.sum_abs / acc.n as f64 } else { 0.0 })?;
    d.set_item("changed_pct", if acc.n > 0 { acc.changed as f64 / acc.n as f64 * 100.0 } else { 0.0 })?;
    let h = PyDict::new(py);
    h.set_item("rows", rc)?; h.set_item("cols", cc)?; h.set_item("row_step", rs)?; h.set_item("col_step", cs)?;
    h.set_item("src_rows", rows)?; h.set_item("src_cols", cols)?; h.set_item("values", heat)?;
    d.set_item("heatmap", h)?;
    d.set_item("backend", "rust")?;
    Ok(d.unbind())
}

fn map_range(path: &str, offset: u64, nbytes: u64) -> PyResult<Mmap> {
    let f = File::open(path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
    // SAFETY: read-only mapping of weight files that aren't modified while open.
    let m = unsafe { Mmap::map(&f) }.map_err(|e| PyIOError::new_err(e.to_string()))?;
    if (offset + nbytes) as usize > m.len() {
        return Err(PyValueError::new_err("tensor extends past the end of the file"));
    }
    Ok(m)
}

/// Compare a tensor between two local files (memory-mapped).
#[pyfunction]
#[pyo3(signature = (path_a, off_a, len_a, dtype_a, path_b, off_b, len_b, dtype_b, shape, heat=128))]
fn diff_files(py: Python<'_>, path_a: &str, off_a: u64, len_a: u64, dtype_a: &str, path_b: &str, off_b: u64, len_b: u64,
              dtype_b: &str, shape: Vec<usize>, heat: usize) -> PyResult<Py<PyDict>> {
    let (ma, mb) = (map_range(path_a, off_a, len_a)?, map_range(path_b, off_b, len_b)?);
    diff_core(py, &ma[off_a as usize..(off_a + len_a) as usize], DType::parse(dtype_a)?,
              &mb[off_b as usize..(off_b + len_b) as usize], DType::parse(dtype_b)?, &shape, heat.max(1))
}

/// Compare two tensors given as bytes.
#[pyfunction]
#[pyo3(signature = (a, dtype_a, b, dtype_b, shape, heat=128))]
fn diff_bytes(py: Python<'_>, a: &[u8], dtype_a: &str, b: &[u8], dtype_b: &str, shape: Vec<usize>, heat: usize) -> PyResult<Py<PyDict>> {
    diff_core(py, a, DType::parse(dtype_a)?, b, DType::parse(dtype_b)?, &shape, heat.max(1))
}

// ===========================================================================
// 2. LoRA merge and model blending, one tensor at a time
// ===========================================================================
/// W' = W + scale * B @ A   (W: out x in in any dtype; A: r x in, B: out x r as f32 bytes)
#[pyfunction]
fn lora_merge(py: Python<'_>, w: &[u8], dtype: &str, out_dim: usize, in_dim: usize, a: &[u8], b: &[u8], r: usize,
              scale: f32, out_dtype: &str) -> PyResult<Py<PyBytes>> {
    let dt = DType::parse(dtype)?;
    let ot = out_type(out_dtype)?;
    if w.len() / dt.size() != out_dim * in_dim || a.len() != r * in_dim * 4 || b.len() != out_dim * r * 4 {
        return Err(PyValueError::new_err("shape mismatch between W, A and B"));
    }
    let (av, bv) = (f32s(a), f32s(b));
    let out = py.allow_threads(|| {
        let sz = out_size(ot);
        let mut out = vec![0u8; out_dim * in_dim * sz];
        out.par_chunks_mut(in_dim * sz).enumerate().for_each(|(i, row)| {
            let mut delta = vec![0f32; in_dim];
            for k in 0..r {
                let bik = bv[i * r + k] * scale;
                if bik == 0.0 { continue; }
                let arow = &av[k * in_dim..(k + 1) * in_dim];
                for (d, &x) in delta.iter_mut().zip(arow) { *d += bik * x; }
            }
            for j in 0..in_dim {
                put(row, j, get(w, i * in_dim + j, dt) + delta[j], ot);
            }
        });
        out
    });
    Ok(PyBytes::new(py, &out).unbind())
}

fn sample_quantile(vals: &mut Vec<f32>, q: f64) -> f32 {
    if vals.is_empty() { return 0.0; }
    let k = ((vals.len() - 1) as f64 * q).round() as usize;
    *vals.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
}

/// Blend N versions of one tensor.
///   linear:          sum_i w_i x_i
///   task_arithmetic: base + sum_i w_i (x_i - base)
///   slerp:           spherical interpolation between x_0 and x_1 at t (w ignored)
///   ties:            base + TIES merge of task vectors (trim to `density`, elect sign, disjoint mean)
#[pyfunction]
#[pyo3(signature = (tensors, dtypes, out_dtype, method, weights, base=None, base_dtype=None, density=0.2, t=0.5))]
fn blend(py: Python<'_>, tensors: Vec<PyBackedBytes>, dtypes: Vec<String>, out_dtype: &str, method: &str, weights: Vec<f32>,
         base: Option<PyBackedBytes>, base_dtype: Option<String>, density: f32, t: f32) -> PyResult<Py<PyBytes>> {
    // PyBackedBytes borrows the Python bytes buffers directly (a Vec<u8> would be filled byte by byte)
    let ot = out_type(out_dtype)?;
    let dts: Vec<DType> = dtypes.iter().map(|d| DType::parse(d)).collect::<PyResult<_>>()?;
    if tensors.is_empty() || tensors.len() != dts.len() {
        return Err(PyValueError::new_err("need one dtype per tensor"));
    }
    let n = tensors[0].len() / dts[0].size();
    if tensors.iter().zip(&dts).any(|(x, d)| x.len() / d.size() != n) {
        return Err(PyValueError::new_err("all tensors must have the same number of elements"));
    }
    let bdt = match &base_dtype { Some(d) => Some(DType::parse(d)?), None => None };
    let needs_base = matches!(method, "task_arithmetic" | "ties");
    if needs_base && (base.is_none() || bdt.is_none()) {
        return Err(PyValueError::new_err(format!("{method} needs a base model")));
    }
    if let (Some(b), Some(d)) = (&base, bdt) {
        if b.len() / d.size() != n { return Err(PyValueError::new_err("base tensor has a different size")); }
    }
    let w = |i: usize| weights.get(i).copied().unwrap_or(1.0);
    let out = py.allow_threads(|| -> Result<Vec<u8>, String> {
        let x = |m: usize, i: usize| get(&tensors[m], i, dts[m]);
        let bx = |i: usize| match (&base, bdt) { (Some(b), Some(d)) => get(b, i, d), _ => 0.0 };
        Ok(match method {
            "linear" => par_fill(n, ot, |i| (0..tensors.len()).map(|m| w(m) * x(m, i)).sum()),
            "task_arithmetic" => par_fill(n, ot, |i| { let b0 = bx(i); b0 + (0..tensors.len()).map(|m| w(m) * (x(m, i) - b0)).sum::<f32>() }),
            "slerp" => {
                if tensors.len() != 2 { return Err("slerp blends exactly two models".into()); }
                let (dot, na, nb) = (0..n).into_par_iter().with_min_len(1 << 15).map(|i| {
                    let (a, b) = (x(0, i) as f64, x(1, i) as f64);
                    (a * b, a * a, b * b)
                }).reduce(|| (0.0, 0.0, 0.0), |p, q| (p.0 + q.0, p.1 + q.1, p.2 + q.2));
                let cos = if na > 0.0 && nb > 0.0 { (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) } else { 1.0 };
                let omega = cos.acos();
                let (ca, cb) = if omega.abs() < 1e-4 { (1.0 - t as f64, t as f64) } else {
                    let s = omega.sin();
                    (((1.0 - t as f64) * omega).sin() / s, (t as f64 * omega).sin() / s)
                };
                par_fill(n, ot, |i| (ca * x(0, i) as f64 + cb * x(1, i) as f64) as f32)
            }
            "ties" => {
                // per-model magnitude threshold from a strided sample: keep the top `density` fraction
                let step = (n / 1_000_000).max(1);
                let thr: Vec<f32> = (0..tensors.len()).map(|m| {
                    let mut s: Vec<f32> = (0..n).step_by(step).map(|i| (x(m, i) - bx(i)).abs()).filter(|v| v.is_finite()).collect();
                    sample_quantile(&mut s, (1.0 - density.clamp(0.0, 1.0)) as f64)
                }).collect();
                // no per-element allocation: task vectors are recomputed in two cheap passes
                let k = tensors.len();
                let ws: Vec<f32> = (0..k).map(w).collect();
                par_fill(n, ot, |i| {
                    let b0 = bx(i);
                    let tv = |m: usize| { let d = x(m, i) - b0; if d != 0.0 && d.abs() >= thr[m] { d } else { 0.0 } };
                    let mut s = 0f32;
                    for m in 0..k { s += ws[m] * tv(m); }
                    let sign = s.signum();
                    let (mut num, mut den) = (0f32, 0f32);
                    for m in 0..k {
                        let v = tv(m);
                        if v != 0.0 && v.signum() == sign { num += ws[m] * v; den += ws[m]; }
                    }
                    b0 + if den > 0.0 { num / den } else { 0.0 }
                })
            }
            other => return Err(format!("unknown method {other} (linear, task_arithmetic, slerp, ties)")),
        })
    }).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out).unbind())
}

/// Re-encode a tensor to F32 / F16 / BF16.
#[pyfunction]
fn convert(py: Python<'_>, data: &[u8], dtype: &str, out_dtype: &str) -> PyResult<Py<PyBytes>> {
    let (dt, ot) = (DType::parse(dtype)?, out_type(out_dtype)?);
    let n = data.len() / dt.size();
    let out = py.allow_threads(|| par_fill(n, ot, |i| get(data, i, dt)));
    Ok(PyBytes::new(py, &out).unbind())
}

// ===========================================================================
// 3. GGUF quantisation (llama.cpp block formats)
// ===========================================================================
/// Q8_0: blocks of 32 -> f16 scale d = amax/127, then 32 x int8 round(x/d). 34 bytes/block.
#[pyfunction]
fn quantize_q8_0(py: Python<'_>, data: &[u8], dtype: &str) -> PyResult<Py<PyBytes>> {
    let dt = DType::parse(dtype)?;
    let n = data.len() / dt.size();
    if n % 32 != 0 { return Err(PyValueError::new_err("Q8_0 needs a multiple of 32 values")); }
    let out = py.allow_threads(|| {
        let mut out = vec![0u8; n / 32 * 34];
        out.par_chunks_mut(34).enumerate().for_each(|(blk, o)| {
            let mut v = [0f32; 32];
            for j in 0..32 { v[j] = get(data, blk * 32 + j, dt); }
            let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            o[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            for j in 0..32 { o[2 + j] = ((v[j] * id).round() as i8) as u8; }
        });
        out
    });
    Ok(PyBytes::new(py, &out).unbind())
}

/// Q4_0: blocks of 32 -> f16 scale d = max/-8 (max = value with the largest magnitude),
/// q = clamp(x/d + 8.5, 0..15); value j and j+16 share a byte (low / high nibble). 18 bytes/block.
#[pyfunction]
fn quantize_q4_0(py: Python<'_>, data: &[u8], dtype: &str) -> PyResult<Py<PyBytes>> {
    let dt = DType::parse(dtype)?;
    let n = data.len() / dt.size();
    if n % 32 != 0 { return Err(PyValueError::new_err("Q4_0 needs a multiple of 32 values")); }
    let out = py.allow_threads(|| {
        let mut out = vec![0u8; n / 32 * 18];
        out.par_chunks_mut(18).enumerate().for_each(|(blk, o)| {
            let mut v = [0f32; 32];
            for j in 0..32 { v[j] = get(data, blk * 32 + j, dt); }
            let (mut amax, mut max) = (0f32, 0f32);
            for &x in &v { if x.abs() > amax { amax = x.abs(); max = x; } }
            let d = max / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            o[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            let q = |x: f32| -> u8 { ((x * id + 8.5) as i32).clamp(0, 15) as u8 };
            for j in 0..16 { o[2 + j] = q(v[j]) | (q(v[j + 16]) << 4); }
        });
        out
    });
    Ok(PyBytes::new(py, &out).unbind())
}

// ===========================================================================
// 4. NF4 dequantisation for the built-in QLoRA on CPU
// ===========================================================================
const NF4: [f32; 16] = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0];

/// packed (2 codes per byte, high nibble first) + absmax per 64 -> n float32 values (bytes)
#[pyfunction]
fn nf4_dequant(py: Python<'_>, packed: &[u8], absmax: &[u8], n: usize) -> PyResult<Py<PyBytes>> {
    let am = f32s(absmax);
    if packed.len() * 2 < n || am.len() * 64 < n {
        return Err(PyValueError::new_err("packed / absmax too short"));
    }
    let out = py.allow_threads(|| {
        let mut out = vec![0u8; n * 4];
        out.par_chunks_mut(64 * 4).enumerate().for_each(|(blk, o)| {
            let s = am[blk];
            for k in 0..o.len() / 4 {
                let i = blk * 64 + k;
                let byte = packed[i / 2];
                let code = if i % 2 == 0 { byte >> 4 } else { byte & 0x0F };
                o[k * 4..k * 4 + 4].copy_from_slice(&(NF4[code as usize] * s).to_le_bytes());
            }
        });
        out
    });
    Ok(PyBytes::new(py, &out).unbind())
}

#[pymodule]
fn model_viz_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stats_file, m)?)?;
    m.add_function(wrap_pyfunction!(stats_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(diff_files, m)?)?;
    m.add_function(wrap_pyfunction!(diff_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(lora_merge, m)?)?;
    m.add_function(wrap_pyfunction!(blend, m)?)?;
    m.add_function(wrap_pyfunction!(convert, m)?)?;
    m.add_function(wrap_pyfunction!(quantize_q8_0, m)?)?;
    m.add_function(wrap_pyfunction!(quantize_q4_0, m)?)?;
    m.add_function(wrap_pyfunction!(nf4_dequant, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
