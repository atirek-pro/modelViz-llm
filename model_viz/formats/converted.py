"""Models converted for other runtimes: CTranslate2 (faster-whisper, …) and Core ML (WhisperKit, …).

CTranslate2  model.bin is a flat list of named variables. It is read as a stream (header fields, then each
             variable's name / shape / dtype / byte count, skipping the data), checked to end exactly at the
             end of the file. Values are read on demand; int8 weights are decoded with their `weight_scale`.
             The data flow comes from the original Hugging Face model the repo names (README / card), accepted
             only if its sizes appear in the file.
Core ML      each component (<Name>.mlmodelc) holds model.mil, a text program listing every operation, and
             weights/weight.bin. Weights are the program's BLOBFILE constants (a 64-byte header per blob points
             to the data); the data flow is the program itself: operations, their inputs and outputs, with
             components joined where one's output name is the next one's input (Mel → encoder → decoder).
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

import numpy as np

from model_viz.formats.loaders import ModelSource, TensorMeta, decode

# --------------------------------------------------------------------------------------------- byte access
class ByteReader:
    """Sequential reader over a local file or an HTTP file (range requests), with cheap skips."""

    CHUNK = 64 * 1024            # headers are small and interleaved with skipped data: fetch little at a time

    def __init__(self, fetch, size: int | None = None):
        self.fetch, self.size = fetch, size
        self.buf, self.base, self.pos = b"", 0, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > self.base + len(self.buf) or self.pos < self.base:
            self.base, self.buf = self.pos, self.fetch(self.pos, max(self.CHUNK, n))
            if len(self.buf) < n:
                raise ValueError("unexpected end of file")
        out = self.buf[self.pos - self.base: self.pos - self.base + n]
        self.pos += n
        return out

    def skip(self, n: int):
        self.pos += n


def _http_fetcher(repo: str, filename: str, revision=None):
    import httpx
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    client = httpx.Client(headers=build_hf_headers(), follow_redirects=True, timeout=120)
    url = hf_hub_url(repo, filename, revision=revision)

    def fetch(start, n):
        for attempt in range(3):
            try:
                r = client.get(url, headers={"Range": f"bytes={start}-{start + n - 1}"})
                r.raise_for_status()
                return r.content
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError):
                if attempt == 2:
                    raise
    return fetch


def _file_fetcher(path: Path):
    def fetch(start, n):
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(n)
    return fetch


# --------------------------------------------------------------------------------------------- CTranslate2
_CT2_DTYPES = {0: ("F32", 4), 1: ("I8", 1), 2: ("I16", 2), 3: ("I32", 4), 4: ("F16", 2), 5: ("BF16", 2)}


def is_ct2(head: bytes) -> bool:
    """model.bin starts with a small version number and a '<Name>Spec' string."""
    if len(head) < 8:
        return False
    version = struct.unpack("<I", head[:4])[0]
    n = struct.unpack("<H", head[4:6])[0]
    return 1 <= version <= 20 and 2 <= n <= 64 and head[6:6 + n - 1].endswith(b"Spec")


def parse_ct2(rb: ByteReader) -> dict:
    u8 = lambda: rb.take(1)[0]                                    # noqa: E731
    u16 = lambda: struct.unpack("<H", rb.take(2))[0]              # noqa: E731
    u32 = lambda: struct.unpack("<I", rb.take(4))[0]              # noqa: E731

    def string():
        return rb.take(u16())[:-1].decode("utf-8", "replace")     # length includes the trailing \0
    version = u32()
    spec, revision = (string(), u32()) if version >= 2 else ("", 0)
    variables = []
    for _ in range(u32()):
        name = string()
        shape = tuple(u32() for _ in range(u8()))
        dt = u8() if version >= 4 else 0
        nbytes = u32()
        variables.append((name, _CT2_DTYPES.get(dt, (f"CT2_TYPE_{dt}", 1))[0], shape, rb.pos, nbytes))
        rb.skip(nbytes)
    aliases = {}
    if version >= 3:
        for _ in range(u32()):
            a = string()
            aliases[a] = string()
    if rb.size is not None and rb.pos != rb.size:
        raise ValueError(f"CTranslate2 file layout not understood (parsed {rb.pos} of {rb.size} bytes)")
    return {"version": version, "spec": spec, "revision": revision, "variables": variables, "aliases": aliases}


def origin_config(candidates, dims: set[int]):
    """config.json of the first candidate Hugging Face repo whose hidden size (and vocabulary) appear in `dims`."""
    from huggingface_hub import hf_hub_download
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    seen = set()
    for repo in candidates:
        if repo in seen or repo.count("/") != 1:
            continue
        seen.add(repo)
        try:
            cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text())
        except Exception:
            continue
        for c in (cfg, cfg.get("text_config")):
            if not isinstance(c, dict) or c.get("model_type") not in CONFIG_MAPPING:
                continue
            hidden = c.get("hidden_size") or c.get("d_model") or c.get("n_embd")
            if hidden and hidden in dims and (not c.get("vocab_size") or c["vocab_size"] in dims):
                return dict(c), repo
    return None, None


def _hub_ids(text: str) -> list[str]:
    ids = re.findall(r"huggingface\.co/([\w.-]+/[\w.-]+)", text) + re.findall(r"[`\[(\s]([A-Za-z][\w.-]*/[\w.-]+)[`\])\s]", text)
    return [i.rstrip(".") for i in ids if not i.lower().startswith(("http", "www"))]


class CT2Source(ModelSource):
    byte_source = False

    def __init__(self, label: str, fetch, size: int, file_label: str, candidates=(), fingerprint=None, kind="ct2"):
        super().__init__(label)
        self.kind = kind
        self._fetch = fetch
        from model_viz.core.cache import cache
        key = f"ct2:{fingerprint}" if fingerprint else None
        info = cache.get_json(key) if key else None
        if info is None:
            info = parse_ct2(ByteReader(fetch, size))
            if key:
                cache.set_json(key, info)
        self.spec = info["spec"]
        for name, dt, shape, off, nbytes in info["variables"]:
            n = name.replace("/", ".")
            self.tensors[n] = TensorMeta(n, dt, shape, file_label, off, nbytes)
        self.files = [file_label]
        dims = {d for m in self.tensors.values() for d in m.shape}
        cfg, origin = origin_config(candidates, dims)
        self.config = cfg or {"ctranslate2_spec": self.spec}
        if origin:
            self.config = {**cfg, "ctranslate2_spec": self.spec, "architectures": cfg.get("architectures")}
            self.inferred_note = (f"CTranslate2 conversion ({self.spec}); data flow of {origin}, the model it was "
                                  "converted from. Weights are shown as stored in the CTranslate2 file.")
            self.processor_repo = origin             # its feature extractor / processor for tracing
        self.fingerprint = fingerprint

    def is_stale(self) -> bool:
        return False

    def load(self, name, max_bytes):
        meta = self.tensors[name]
        if meta.dtype not in ("F32", "F16", "BF16", "I8", "I16", "I32"):
            raise ValueError(f"{meta.dtype} values can't be decoded")
        size = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "I16": 2, "I32": 4}[meta.dtype]
        row = int(np.prod(meta.shape[1:])) if len(meta.shape) > 1 else 1
        rows_total = meta.shape[0] if meta.shape else 1
        rows = max(1, min(rows_total, max_bytes // max(1, row * size)))
        raw = self._fetch(meta.offset, rows * row * size)
        arr = decode(raw, meta.dtype).reshape((rows,) + tuple(meta.shape[1:])) if meta.shape else decode(raw, meta.dtype)
        scale = self.tensors.get(name + "_scale")
        if meta.dtype == "I8" and scale is not None:                 # int8 weights: real = q / scale (per row)
            s = decode(self._fetch(scale.offset, scale.nbytes), scale.dtype)
            arr = arr / (s[:rows].reshape((-1,) + (1,) * (arr.ndim - 1)) if s.size > 1 else s)
        sampled = rows < rows_total
        return arr.astype(np.float32), sampled


# --------------------------------------------------------------------------------------------- Core ML
_MIL_DTYPES = {"fp16": ("F16", 2), "fp32": ("F32", 4), "int8": ("I8", 1), "uint8": ("U8", 1), "int32": ("I32", 4), "bf16": ("BF16", 2)}
_T = r"tensor<\w+, \[[^\]]*\]>"


def _nice(name: str) -> str:
    """'layers_0_self_attn_q_proj_weight_to_fp16' -> 'layers.0.self_attn_q_proj.weight'."""
    n = re.sub(r"(_to_fp16|_to_fp32|_cast_fp16|_cast_fp32|_palettized|_quantized)+$", "", name)
    n = re.sub(r"_(\d+)_", r".\1.", n)
    n = re.sub(r"_(weight|bias)$", r".\1", n)
    return n.replace("..", ".").strip(".")


def parse_mil(text: str) -> dict:
    """Inputs, outputs, BLOBFILE weight constants and operations of the main function of a model.mil."""
    head = re.search(r"func main<[^>]*>\((.*?)\) \{", text, re.S)
    inputs = re.findall(rf"({_T}) (\w+)", head.group(1)) if head else []
    ret = re.findall(r"\} -> \(([^)]*)\);", text)
    outputs = [o.strip() for o in ret[-1].split(",")] if ret else []
    weights, ops, literals = {}, [], set()
    for line in text.splitlines():
        line = line.strip()
        if " = " not in line or not line.startswith("tensor<"):
            continue
        left, right = line.split(" = ", 1)
        outs = re.findall(r"> (\w+)", left)
        shape_m = re.match(r"tensor<(\w+), \[([^\]]*)\]>", left)
        dtype, shape = shape_m.group(1), tuple(int(x) for x in shape_m.group(2).split(",") if x.strip().isdigit())
        opm = re.match(r"([\w.]+)\((.*)\)\[name", right)
        if not opm:
            continue
        op, args = opm.group(1), opm.group(2)
        if op == "const":
            blob = re.search(r"BLOBFILE\(path = (?:tensor<string, \[\]>|string)\(\"([^\"]+)\"\), offset = (?:tensor<uint64, \[\]>|uint64)\((\d+)\)", right)
            if blob:
                weights[outs[0]] = {"dtype": dtype, "shape": shape, "path": blob.group(1), "offset": int(blob.group(2))}
            else:
                literals.add(outs[0])
            continue
        refs = re.findall(r"\b([A-Za-z_]\w*)\b", args)
        ops.append({"outs": outs, "op": op.split(".")[-1], "refs": refs, "shape": list(shape), "dtype": dtype})
    return {"inputs": [(n, t) for t, n in inputs], "outputs": outputs, "weights": weights, "ops": ops, "literals": literals}


class CoreMLSource(ModelSource):
    """One variant (folder) of Core ML components (*.mlmodelc) from a Hub repo or a local folder."""
    byte_source = False

    def __init__(self, label: str, variant: str, components: dict, read_text, fetch_for, variants=(), fingerprint=None,
                 kind="coreml", candidates=()):
        super().__init__(label)
        self.kind = kind
        self.variant, self.variants = variant, list(variants)
        self._fetch_for = fetch_for
        self.programs = {}
        for comp, base in components.items():
            prog = parse_mil(read_text(f"{base}/model.mil"))
            try:
                prog["metadata"] = json.loads(read_text(f"{base}/metadata.json"))
            except Exception:
                prog["metadata"] = None
            self.programs[comp] = prog
            for var, w in prog["weights"].items():
                name = f"{comp}.{_nice(var)}"
                dt, size = _MIL_DTYPES.get(w["dtype"], (w["dtype"].upper(), 0))
                rel = w["path"].replace("@model_path/", "")
                self.tensors[name] = TensorMeta(name, dt, w["shape"], f"{base}/{rel}", w["offset"], math.prod(w["shape"]) * size)
                w["tensor"] = name
        self.files = sorted({m.file for m in self.tensors.values()})
        dims = {d for m in self.tensors.values() for d in m.shape}
        cfg, origin = origin_config(candidates, dims) if candidates else (None, None)
        self.config = {"coreml_components": list(components), "coreml_variant": variant}
        self.origin = origin
        self.fingerprint = fingerprint
        self.inferred_note = (f"Core ML program ({', '.join(components)}) of variant {variant}"
                              + (f" ({len(self.variants)} variants in the repo; open <repo>/<variant> for another)" if len(self.variants) > 1 else "")
                              + ": the data flow is the compiled program itself.")

    def is_stale(self) -> bool:
        return False

    def load(self, name, max_bytes):
        meta = self.tensors[name]
        if meta.dtype not in ("F16", "F32", "I8", "U8", "I32", "BF16"):
            raise ValueError(f"{meta.dtype} constants (compressed / palettised) can't be decoded here")
        fetch = self._fetch_for(meta.file)
        sentinel, _, size, data_off = struct.unpack("<IIQQ", fetch(meta.offset, 24))
        if sentinel != 0xDEADBEEF:
            raise ValueError("unexpected Core ML weight blob header")
        esize = {"F16": 2, "F32": 4, "I8": 1, "U8": 1, "I32": 4, "BF16": 2}[meta.dtype]
        row = int(np.prod(meta.shape[1:])) if len(meta.shape) > 1 else 1
        rows_total = meta.shape[0] if meta.shape else 1
        rows = max(1, min(rows_total, max_bytes // max(1, row * esize)))
        raw = fetch(data_off, rows * row * esize)
        arr = decode(raw, meta.dtype).reshape((rows,) + tuple(meta.shape[1:]))
        return arr.astype(np.float32), rows < rows_total


_MIL_PASS = {"reshape", "transpose", "cast", "expand_dims", "squeeze", "identity", "slice_by_index", "slice_by_size",
             "split", "gather", "tile"}
_MIL_LABEL = {"einsum": "matmul", "matmul": "matmul", "linear": "linear", "conv": "conv", "softmax": "softmax", "gelu": "GELU",
              "silu": "SiLU", "add": "add", "mul": "mul", "layer_norm": "layer_norm", "batch_norm": "norm", "rsqrt": "rsqrt",
              "reduce_mean": "mean", "sub": "sub", "concat": "concat", "real_div": "div"}


def mil_graph(src: CoreMLSource) -> dict:
    """Display graph (nodes, edges, blocks) of the Core ML program(s): one node per operation; operations that
    use stored weights are module nodes named after their weights; components are joined by tensor name."""
    nodes, order, edges, producer = {}, [], set(), {}
    blocks: list[str] = []
    later_inputs = {}
    comps = list(src.programs)
    for i, c in enumerate(comps):
        for n, _ in src.programs[c]["inputs"]:
            later_inputs.setdefault(n, []).append(i)

    def add(nid, **kw):
        if nid not in nodes:
            nodes[nid] = {"id": nid, **kw}
            order.append(nid)
    for ci, comp in enumerate(comps):
        prog = src.programs[comp]
        for name, _ in prog["inputs"]:
            if name in producer:                 # fed by an earlier component's output
                continue
            add(f"in:{comp}:{name}", type="io", label=name, module="", shape=None, tree_path=None)
            producer[name] = f"in:{comp}:{name}"
        current_block = None
        for k, op in enumerate(prog["ops"]):
            wrefs = [r for r in op["refs"] if r in prog["weights"]]
            data_refs = [r for r in op["refs"] if r in producer and r not in prog["weights"]]
            if wrefs:
                t = prog["weights"][wrefs[0]]["tensor"]
                mod_path = t.rsplit(".", 1)[0] if t.endswith((".weight", ".bias")) else t
                m = re.match(r"(.+?\.\d+)\.", mod_path + ".")
                current_block = m.group(1) if m else None
                if current_block and current_block not in blocks:
                    blocks.append(current_block)
                nid = f"mod:{mod_path}"
                add(nid, type="module", label=mod_path.rsplit(".", 1)[-1], module=mod_path, cls=op["op"],
                    shape=op["shape"], tree_path=mod_path)
            elif op["op"] in _MIL_PASS and data_refs:
                for o in op["outs"]:
                    producer[o] = producer[data_refs[0]]
                continue
            else:
                nid = f"op:{comp}:{k}"
                where = f"{current_block}.{op['op']}_{k}" if current_block else comp
                add(nid, type="op", label=_MIL_LABEL.get(op["op"], op["op"]), module=where, cls=None, shape=op["shape"],
                    tree_path=None)
            for r in data_refs:
                s = producer[r]
                if s != nid:
                    edges.add((s, nid))
            for o in op["outs"]:
                producer[o] = nid
        for o in prog["outputs"]:
            if o in later_inputs and any(j > ci for j in later_inputs[o]):
                continue
            add(f"out:{comp}:{o}", type="io", label=o if o != "output" else "output", module="", shape=None, tree_path=None)
            if o in producer:
                edges.add((producer[o], f"out:{comp}:{o}"))
    blocks = [b for b in blocks if not any(b.startswith(o + ".") for o in blocks if o != b)]
    return {"nodes": [nodes[i] for i in order], "edges": [list(e) for e in sorted(edges)],
            "blocks": [{"path": b, "tree_path": b, "cls": None} for b in blocks], "classes": {}}
