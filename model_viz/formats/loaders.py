"""Model sources.

A source exposes the *metadata* of every tensor (name, dtype, shape) without
loading the model, and can load one tensor's data on demand.

Supported:
  - Hugging Face repos with .safetensors weights. Only the file headers are
    fetched (HTTP range requests), so even large models open instantly; tensor
    data is range-fetched one tensor at a time when you click on it.
  - Local .safetensors file or a directory of them (custom / fine-tuned models).
  - Local PyTorch checkpoints (.bin / .pt / .pth state dicts), file or directory.
  - Local JAX/Flax Orbax checkpoints (Kaggle Gemma Flax weights, Tunix/NNX
    training checkpoints). Arrays are read row-sliced through tensorstore.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}

_NUMPY_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U64": np.uint64, "U32": np.uint32, "U16": np.uint16, "U8": np.uint8,
    "BOOL": np.uint8,
}


@dataclass
class TensorMeta:
    name: str
    dtype: str
    shape: tuple[int, ...]
    file: str
    offset: int = 0   # absolute byte offset of the tensor data inside `file`
    nbytes: int = 0

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


# ----------------------------------------------------------------------------
# Decoding raw bytes -> float32
# ----------------------------------------------------------------------------
def _f8_e4m3_table() -> np.ndarray:
    table = np.zeros(256, np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        exp, man = (b >> 3) & 0xF, b & 0x7
        if exp == 0xF and man == 0x7:
            table[b] = np.nan
        elif exp == 0:
            table[b] = sign * (man / 8) * 2.0 ** -6
        else:
            table[b] = sign * (1 + man / 8) * 2.0 ** (exp - 7)
    return table


_F8_E4M3 = _f8_e4m3_table()


def decode(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if dtype == "F8_E5M2":   # = upper byte of an IEEE float16
        return (np.frombuffer(raw, np.uint8).astype(np.uint16) << 8).view(np.float16).astype(np.float32)
    if dtype == "F8_E4M3":
        return _F8_E4M3[np.frombuffer(raw, np.uint8)]
    if dtype in _NUMPY_DTYPES:
        return np.frombuffer(raw, _NUMPY_DTYPES[dtype]).astype(np.float32)
    raise ValueError(f"Unsupported dtype {dtype}")


def _plan_read(meta: TensorMeta, max_bytes: int) -> tuple[int, tuple[int, ...], bool]:
    """How many bytes to read so large tensors are sampled by leading rows."""
    if meta.nbytes <= max_bytes:
        return meta.nbytes, meta.shape, False
    item = DTYPE_BYTES[meta.dtype]
    if len(meta.shape) >= 2:
        row_bytes = meta.nbytes // meta.shape[0]
        if row_bytes <= max_bytes:
            rows = max_bytes // row_bytes
            return rows * row_bytes, (rows, *meta.shape[1:]), True
    n = max_bytes // item
    return n * item, (n,), True


# ----------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------
class ModelSource:
    kind = "base"
    byte_source = False     # True when tensors are raw little-endian bytes we can hand to Rust
    fingerprint = ""        # identifies this exact model version (cache keys)
    st_pipeline: list = []  # sentence-transformers stages after the transformer (Pooling, Dense, Normalize)

    def _local_fingerprint(self, files):
        from model_viz.core.cache import fingerprint_files
        self._fp_files = [Path(f) for f in files]
        self.fingerprint = f"{self.kind}:{fingerprint_files(self._fp_files)}"

    def is_stale(self) -> bool:
        """Local files changed on disk since this source was opened (cheap: stat only)."""
        files = getattr(self, "_fp_files", None)
        if not files:
            return False
        from model_viz.core.cache import fingerprint_files
        return f"{self.kind}:{fingerprint_files(files)}" != self.fingerprint

    def __init__(self, label: str):
        self.label = label
        self.tensors: dict[str, TensorMeta] = {}
        self.config: dict = {}
        self.files: list[str] = []

    def _read(self, meta: TensorMeta, length: int) -> bytes:
        raise NotImplementedError

    def read_raw(self, name: str, max_bytes: int) -> tuple[bytes, tuple[int, ...], bool]:
        """Raw bytes of (a leading-row sample of) one tensor: (bytes, shape of bytes, sampled?)."""
        meta = self.tensors[name]
        length, shape, sampled = _plan_read(meta, max_bytes)
        return self._read(meta, length), shape, sampled

    def raw_location(self, name: str):
        """(path, offset, nbytes) when the tensor sits uncompressed in a local file, else None."""
        return None

    def load(self, name: str, max_bytes: int) -> tuple[np.ndarray, bool]:
        """Return (float32 array, sampled?) for one tensor."""
        meta = self.tensors[name]
        length, shape, sampled = _plan_read(meta, max_bytes)
        arr = decode(self._read(meta, length), meta.dtype)
        return arr.reshape(shape), sampled


def _parse_safetensors_header(read: Callable[[int, int], bytes], file: str) -> list[TensorMeta]:
    (n,) = struct.unpack("<Q", read(0, 8))
    if n <= 0 or n > 200_000_000:
        raise ValueError(f"{file} is not a valid safetensors file")
    header = json.loads(read(8, n))
    base = 8 + n
    metas = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        metas.append(TensorMeta(name, info["dtype"], tuple(info["shape"]), file, base + begin, end - begin))
    return metas


def _load_st_pipeline(read_json, header_for):
    """sentence-transformers models list their stages in modules.json:
    0 = the transformer, then e.g. 1_Pooling, 2_Dense (own weights), 3_Normalize."""
    mods = read_json("modules.json")
    if not isinstance(mods, list):
        return [], []
    pipeline, tensors = [], []
    for m in sorted(mods, key=lambda x: int(x.get("idx", 0))):
        path, typ = m.get("path") or "", (m.get("type") or "").rsplit(".", 1)[-1]
        if not path or typ == "Transformer":
            continue
        cfg = read_json(f"{path}/config.json") or {}
        entry = {"name": path, "type": typ, "config": {k: v for k, v in cfg.items() if not isinstance(v, (dict, list))}}
        if typ == "Dense":
            for mm in header_for(f"{path}/model.safetensors") or []:
                mm.name = f"{path}.{mm.name}"
                tensors.append(mm)
        pipeline.append(entry)
    return pipeline, tensors


class LocalSafetensors(ModelSource):
    kind = "local-safetensors"
    byte_source = True

    def raw_location(self, name):
        m = self.tensors[name]
        return str(self.root / m.file), m.offset, m.nbytes

    def __init__(self, path: Path):
        super().__init__(str(path))
        files = [path] if path.is_file() else sorted(path.glob("*.safetensors"))
        if not files:
            raise ValueError(f"No .safetensors files in {path}")
        self.root = files[0].parent
        for f in files:
            with open(f, "rb") as fh:
                def read(start, length, fh=fh):
                    fh.seek(start)
                    return fh.read(length)
                for m in _parse_safetensors_header(read, f.name):
                    self.tensors[m.name] = m
            self.files.append(f.name)
        cfg = self.root / "config.json"
        if cfg.exists():
            self.config = json.loads(cfg.read_text())

        def read_json(rel):
            f = self.root / rel
            return json.loads(f.read_text()) if f.exists() else None

        def header_for(rel):
            f = self.root / rel
            if not f.exists():
                return None
            with open(f, "rb") as fh:
                return _parse_safetensors_header(lambda s, n: (fh.seek(s), fh.read(n))[1], rel)
        self.st_pipeline, extra = _load_st_pipeline(read_json, header_for)
        for m in extra:
            self.tensors[m.name] = m
        self._local_fingerprint(files + ([cfg] if cfg.exists() else []) + [self.root / "modules.json"])

    def _read(self, meta, length):
        with open(self.root / meta.file, "rb") as fh:
            fh.seek(meta.offset)
            return fh.read(length)


class HuggingFaceSource(ModelSource):
    kind = "huggingface"
    byte_source = True

    def __init__(self, repo_id: str, revision: str | None = None):
        import httpx
        from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
        from huggingface_hub.utils import build_hf_headers

        super().__init__(repo_id if not revision else f"{repo_id}@{revision}")
        self.repo_id, self.revision = repo_id, revision
        self._url = lambda f: hf_hub_url(repo_id, f, revision=revision)
        tmo = float(os.environ.get("MODEL_VIZ_HTTP_TIMEOUT", "120"))
        self._client = httpx.Client(headers=build_hf_headers(), follow_redirects=True,
                                    timeout=httpx.Timeout(tmo, connect=15))

        from model_viz.core.cache import cache
        info = HfApi().model_info(repo_id, revision=revision)
        self.sha = info.sha
        self.fingerprint = f"hf:{repo_id}@{info.sha}"
        hit = cache.get_json(f"headers:{self.fingerprint}")
        if hit:      # same commit seen before: no header downloads at all
            for name, dtype, shape, file, off, nbytes in hit["tensors"]:
                self.tensors[name] = TensorMeta(name, dtype, tuple(shape), file, off, nbytes)
            self.files, self.config = hit["files"], hit["config"]
            self.st_pipeline = hit.get("st_pipeline", [])
            return
        repo_files = [s.rfilename for s in (info.siblings or [])] or HfApi().list_repo_files(repo_id, revision=revision)

        if "model.safetensors.index.json" in repo_files:
            idx = json.loads(Path(hf_hub_download(repo_id, "model.safetensors.index.json", revision=revision)).read_text())
            st_files = sorted(set(idx["weight_map"].values()))
        else:
            st_files = [f for f in repo_files if f.endswith(".safetensors") and "/" not in f]
        if not st_files:
            raise ValueError(
                f"{repo_id} has no .safetensors weights at the repo root. "
                "Download it and open the local folder instead (PyTorch .bin is supported locally)."
            )

        # Headers of all shards in parallel, one request each (a 72B model has 37 shards)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(16, len(st_files))) as pool:
            parsed = list(pool.map(self._remote_header, st_files))
        for f, metas in zip(st_files, parsed):
            for m in metas:
                self.tensors[m.name] = m
            self.files.append(f)

        if "config.json" in repo_files:
            self.config = json.loads(Path(hf_hub_download(repo_id, "config.json", revision=revision)).read_text())
        def read_json(rel):
            if rel not in repo_files:
                return None
            return json.loads(Path(hf_hub_download(repo_id, rel, revision=revision)).read_text())

        def header_for(rel):
            return self._remote_header(rel) if rel in repo_files else None
        self.st_pipeline, extra = _load_st_pipeline(read_json, header_for)
        for m in extra:
            self.tensors[m.name] = m
        cache.set_json(f"headers:{self.fingerprint}", {
            "tensors": [[m.name, m.dtype, list(m.shape), m.file, m.offset, m.nbytes] for m in self.tensors.values()],
            "files": self.files, "config": self.config, "st_pipeline": self.st_pipeline})

    def _remote_header(self, f: str) -> list[TensorMeta]:
        """Fetch the first 512 KB speculatively: it holds the whole header for almost every file;
        a second request is made only if the header is bigger."""
        url = self._url(f)
        head = self._range(url, 0, 512 * 1024, allow_short=True)
        (n,) = struct.unpack("<Q", head[:8])
        if 8 + n > len(head):
            head = head + self._range(url, len(head), 8 + n - len(head))
        return _parse_safetensors_header(lambda s, k: head[s:s + k], f)

    def _range(self, url: str, start: int, length: int, allow_short: bool = False) -> bytes:
        import httpx
        try:
            r = self._client.get(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
        except httpx.TimeoutException as e:
            size = f"{length / 2**20:.0f} MB" if length >= 2**20 else f"{max(1, length // 1024)} KB"
            raise IOError(f"Hugging Face download timed out after {self._client.timeout.read:.0f}s while reading "
                          f"{size} (the connection to huggingface.co is slow right now; "
                          "set MODEL_VIZ_HTTP_TIMEOUT to wait longer)") from e
        if r.status_code in (401, 403):
            raise PermissionError(
                f"{self.repo_id} is gated or private: accept its license on huggingface.co "
                "and run `huggingface-cli login` (or set HF_TOKEN)."
            )
        r.raise_for_status()
        if r.status_code != 206 and len(r.content) != length and not (allow_short and r.status_code == 200 and len(r.content) < length):
            raise IOError("Server ignored the byte-range request")
        return r.content[:length]

    def _read(self, meta, length):
        from model_viz.core.cache import tensor_disk_cache
        key = f"{self.fingerprint}:{meta.name}:{length}"
        data = tensor_disk_cache.get(key)
        if data is None:
            data = self._range(self._url(meta.file), meta.offset, length)
            if length >= 1 << 20:      # only worth keeping for big tensors
                tensor_disk_cache.put(key, data)
        return data


_TORCH_DTYPES = {
    "float32": "F32", "float16": "F16", "bfloat16": "BF16", "float64": "F64",
    "int64": "I64", "int32": "I32", "int16": "I16", "int8": "I8", "uint8": "U8", "bool": "BOOL",
    "float8_e4m3fn": "F8_E4M3", "float8_e5m2": "F8_E5M2",
}


class TorchCheckpoint(ModelSource):
    kind = "local-torch"

    def __init__(self, path: Path):
        import torch

        super().__init__(str(path))
        files = [path] if path.is_file() else sorted(
            p for ext in ("*.bin", "*.pt", "*.pth") for p in path.glob(ext)
        )
        if not files:
            raise ValueError(f"No PyTorch checkpoint files in {path}")
        self._t: dict = {}
        for f in files:
            try:
                obj = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
            except RuntimeError:
                obj = torch.load(f, map_location="cpu", weights_only=True)
            for key in ("state_dict", "model", "module"):
                if isinstance(obj, dict) and isinstance(obj.get(key), dict):
                    obj = obj[key]
            self._walk("", obj, f.name)
            self.files.append(f.name)
        if not self.tensors:
            raise ValueError(f"No tensors found in {path}")
        self._local_fingerprint(files)
        cfg = files[0].parent / "config.json"
        if cfg.exists():
            self.config = json.loads(cfg.read_text())

    def _walk(self, prefix: str, obj, file: str):
        import torch

        if isinstance(obj, torch.Tensor):
            dtype = _TORCH_DTYPES.get(str(obj.dtype).removeprefix("torch."), str(obj.dtype))
            self._t[prefix] = obj
            self.tensors[prefix] = TensorMeta(
                prefix, dtype, tuple(obj.shape), file, 0, obj.numel() * obj.element_size()
            )
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._walk(f"{prefix}.{k}" if prefix else str(k), v, file)

    def load(self, name, max_bytes):
        meta = self.tensors[name]
        _, shape, sampled = _plan_read(meta, max_bytes) if meta.dtype in DTYPE_BYTES else (0, meta.shape, False)
        t = self._t[name]
        if sampled:
            t = t[: shape[0]] if len(shape) == len(meta.shape) else t.reshape(-1)[: shape[0]]
        return t.float().numpy(), sampled


_NP_TO_ST = {
    "float64": "F64", "float32": "F32", "float16": "F16", "bfloat16": "BF16",
    "int64": "I64", "int32": "I32", "int16": "I16", "int8": "I8",
    "uint64": "U64", "uint32": "U32", "uint16": "U16", "uint8": "U8", "bool": "BOOL",
    "float8_e4m3fn": "F8_E4M3", "float8_e5m2": "F8_E5M2",
}
# NNX state checkpoints wrap every array in {"value": ...}; drop that level from display names.
_NNX_LEAF_KEYS = {"value", "raw_value"}


def _is_orbax_dir(p: Path) -> bool:
    return p.is_dir() and any((p / f).exists() for f in ("_METADATA", "manifest.ocdbt", "_CHECKPOINT_METADATA"))


def find_orbax_dir(p: Path) -> Path | None:
    """`p` itself, or the newest Orbax item below it (e.g. ckpts/<step>/model_params)."""
    if _is_orbax_dir(p) and (p / "_METADATA").exists():
        return p
    if not p.is_dir():
        return None
    found = [d for d in p.rglob("*") if d.is_dir() and (d / "_METADATA").exists() and d.relative_to(p).parts.__len__() <= 3]
    if not found:
        return p if _is_orbax_dir(p) else None

    def step_key(d: Path):
        nums = [int(x) for x in d.relative_to(p).parts if x.isdigit()]
        return (nums[-1] if nums else -1, str(d))
    return max(found, key=step_key)


class OrbaxCheckpoint(ModelSource):
    """JAX/Flax checkpoints saved with Orbax (Kaggle Gemma Flax weights, Tunix/NNX training checkpoints)."""
    kind = "local-orbax"

    def __init__(self, path: Path):
        import jax
        import orbax.checkpoint as ocp

        root = find_orbax_dir(path)
        if root is None:
            raise ValueError(f"No Orbax checkpoint found in {path}")
        super().__init__(str(root))
        self.root = root
        meta = ocp.PyTreeCheckpointer().metadata(root)
        tree = getattr(meta, "item_metadata", meta)
        tree = getattr(tree, "tree", tree)
        md_file = root / "_METADATA"
        md = json.loads(md_file.read_text()) if md_file.exists() else {}
        self._use_ocdbt = md.get("use_ocdbt", (root / "manifest.ocdbt").exists())
        self._drivers = ["zarr3", "zarr"] if md.get("use_zarr3") else ["zarr", "zarr3"]
        self._keys: dict[str, str] = {}

        for kp, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
            if not hasattr(leaf, "shape"):
                continue
            parts = [str(getattr(k, "key", getattr(k, "idx", getattr(k, "name", k)))) for k in kp]
            storage_key = ".".join(parts)
            while len(parts) > 1 and parts[-1] in _NNX_LEAF_KEYS:
                parts.pop()
            name = ".".join(parts)
            np_dtype = np.dtype(leaf.dtype)
            dtype = _NP_TO_ST.get(np_dtype.name, np_dtype.name.upper())
            shape = tuple(int(s) for s in leaf.shape)
            self.tensors[name] = TensorMeta(name, dtype, shape, root.name, 0, math.prod(shape) * np_dtype.itemsize)
            self._keys[name] = storage_key
        if not self.tensors:
            raise ValueError(f"Orbax checkpoint at {root} contains no arrays")
        self._local_fingerprint([p for p in root.rglob("*") if p.is_file()][:2000])
        self.files = [root.name]
        for cfg in (root / "config.json", root.parent / "config.json"):
            if cfg.exists():
                self.config = json.loads(cfg.read_text())
                break

    def _open(self, key: str):
        import tensorstore as ts

        kv = ({"driver": "ocdbt", "base": f"file://{self.root}", "path": key} if self._use_ocdbt
              else {"driver": "file", "path": str(self.root / key)})
        err = None
        for drv in self._drivers:
            try:
                return ts.open({"driver": drv, "kvstore": kv}, open=True).result()
            except Exception as e:
                err = e
        raise err

    def load(self, name, max_bytes):
        meta = self.tensors[name]
        _, shape, sampled = _plan_read(meta, max_bytes) if meta.dtype in DTYPE_BYTES else (0, meta.shape, False)
        arr = self._open(self._keys[name])
        if sampled and len(shape) == len(meta.shape):
            data = arr[: shape[0]].read().result()
        elif sampled:
            data = np.asarray(arr[0].read().result()).reshape(-1)[: shape[0]]
        else:
            data = arr.read().result()
        return np.asarray(data).astype(np.float32), sampled


class Pt2Program(TorchCheckpoint):
    """A torch.export program saved with torch.export.save (.pt2): weights + traced graph."""
    kind = "local-pt2"

    def __init__(self, path: Path):
        import torch

        ModelSource.__init__(self, str(path))
        self.ep = torch.export.load(str(path))
        self._local_fingerprint([path])
        self._t = {}
        for name, t in {**self.ep.state_dict, **getattr(self.ep, "constants", {})}.items():
            if isinstance(t, torch.Tensor):
                self._walk(name, t.detach(), path.name)
        self.files = [path.name]
        cfg = path.parent / "config.json"
        if cfg.exists():
            self.config = json.loads(cfg.read_text())


_ONNX_DTYPES = {1: "F32", 10: "F16", 16: "BF16", 11: "F64", 6: "I32", 7: "I64", 3: "I8", 2: "U8", 5: "I16", 4: "U16", 9: "BOOL"}


class OnnxSource(ModelSource):
    """ONNX model: initializers are the weights; the operator graph is read by graph_sources.OnnxArch."""
    kind = "local-onnx"

    def __init__(self, path: Path):
        import onnx

        super().__init__(str(path))
        self.path = path
        self.model = onnx.load(str(path), load_external_data=False)
        self._local_fingerprint([path])
        g = self.model.graph
        consumer = {}
        for n in g.node:
            scope = ".".join(p for p in (n.name or "").strip("/").split("/")[:-1] if p) if (n.name or "").startswith("/") else ""
            for i in n.input:
                consumer.setdefault(i, scope)
        self._init = {}
        for init in g.initializer:
            name = init.name
            if name.startswith("onnx::") or "." not in name:
                # anonymous initializer: show it under the module that uses it
                scope = consumer.get(name, "")
                safe = re.sub(r"[^A-Za-z0-9_]", "_", name.replace("onnx::", ""))
                name = f"{scope}.{safe}" if scope else safe
            shape = tuple(int(d) for d in init.dims)
            dtype = _ONNX_DTYPES.get(init.data_type, f"ONNX{init.data_type}")
            self.tensors[name] = TensorMeta(name, dtype, shape, path.name, 0, math.prod(shape) * DTYPE_BYTES.get(dtype, 4))
            self._init[name] = init
        self.files = [path.name]
        cfg = path.parent / "config.json"
        if cfg.exists():
            self.config = json.loads(cfg.read_text())

    def load(self, name, max_bytes):
        from onnx import numpy_helper

        init = self._init[name]
        meta = self.tensors[name]
        if init.data_location == 1:   # EXTERNAL
            ext = {e.key: e.value for e in init.external_data}
            f = self.path.parent / ext["location"]
            length, shape, sampled = _plan_read(meta, max_bytes)
            with open(f, "rb") as fh:
                fh.seek(int(ext.get("offset", 0)))
                raw = fh.read(length)
            return decode(raw, meta.dtype).reshape(shape), sampled
        arr = numpy_helper.to_array(init).astype(np.float32)
        _, shape, sampled = _plan_read(meta, max_bytes)
        if sampled:
            arr = arr[: shape[0]] if len(shape) == arr.ndim else arr.reshape(-1)[: shape[0]]
        return arr, sampled


def gguf_config(meta: dict, header_path: str | Path, card_base_models=()) -> tuple[dict, str | None]:
    """A Hugging Face config for a GGUF file, without any per-architecture code here:
      1. transformers' own GGUF reader (load_gguf_checkpoint: every architecture transformers maps)
      2. the config of the model the file was converted from (its metadata / repo card), if sizes match
      3. otherwise only what the file says (the tree and weights still work; no data flow)
    -> (config, note)."""
    base = {"gguf_architecture": meta.get("general.architecture"), "gguf_file_type": meta.get("general.file_type")}
    try:
        from transformers.modeling_gguf_pytorch_utils import load_gguf_checkpoint
        cfg = load_gguf_checkpoint(str(header_path), return_tensors=False).get("config") or {}
        if cfg.get("model_type"):
            import transformers
            cfg = {k: v for k, v in cfg.items() if v is not None}
            transformers.AutoConfig.for_model(cfg["model_type"], **{k: v for k, v in cfg.items() if k != "model_type"})   # must be valid
            return {**cfg, **base}, None
    except Exception:
        pass
    origin_cfg, origin = gguf_origin_config(meta, card_base_models)
    if origin_cfg:
        return ({**origin_cfg, **base, "architectures": None},
                f"Architecture from {origin} (the model this GGUF was converted from).")
    return {k: v for k, v in base.items() if v is not None}, None


class GGUFSource(ModelSource):
    """A llama.cpp GGUF file (any quantisation). Quantised tensors are decoded with gguf's
    reference implementation for statistics."""
    kind = "local-gguf"

    def __init__(self, path: Path):
        import gguf

        super().__init__(str(path))
        self.path = path
        self.reader = gguf.GGUFReader(str(path))
        self._t = {}
        for t in self.reader.tensors:
            shape = tuple(int(x) for x in reversed(list(t.shape)))       # ggml order -> row-major
            qname = t.tensor_type.name
            self.tensors[t.name] = TensorMeta(t.name, qname, shape, path.name, int(t.data_offset), int(t.n_bytes))
            self._t[t.name] = t
        self.files = [path.name]
        self.metadata = self._fields()
        self.config, note = gguf_config(self.metadata, path)
        if note:
            self.inferred_note = note
        self._local_fingerprint([path])

    def _fields(self) -> dict:
        out = {}
        for k, f in self.reader.fields.items():
            if k.startswith("tokenizer.ggml.") and k not in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
                continue                                     # skip the (huge) token lists
            try:
                v = f.contents()
            except Exception:
                continue
            if isinstance(v, (str, int, float, bool)) or (isinstance(v, list) and len(v) < 64):
                out[k] = v
        return out

    def load(self, name, max_bytes):
        import gguf

        t, meta = self._t[name], self.tensors[name]
        data, sampled = t.data, False
        if meta.nbytes > max_bytes and data.ndim >= 2:          # leading rows only
            rows = max(1, int(data.shape[0] * max_bytes / meta.nbytes))
            data, sampled = data[:rows], True
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            arr = np.asarray(data, dtype=np.float32)
        else:
            arr = gguf.quants.dequantize(np.asarray(data), t.tensor_type).astype(np.float32)
        if not sampled:
            arr = arr.reshape(meta.shape)
        return arr, sampled


# ----------------------------------------------------------------------------
# Hub repos without safetensors
# ----------------------------------------------------------------------------
class _RemoteBytes:
    """Sequential reader over an HTTP file, fetched in chunks with range requests as the parser advances."""

    CHUNK = 4 * 2**20

    def __init__(self, fetch):
        self.fetch, self.buf, self.base, self.pos = fetch, b"", 0, 0

    def take(self, n: int) -> bytes:
        while self.pos + n > self.base + len(self.buf):
            more = self.fetch(self.base + len(self.buf), max(self.CHUNK, n))
            if not more:
                raise ValueError("unexpected end of the GGUF header")
            self.buf += more
        out = self.buf[self.pos - self.base: self.pos - self.base + n]
        self.pos += n
        return out


def _parse_gguf_header(rb: _RemoteBytes):
    """(metadata, [(name, ggml_shape, ggml_type, offset)], data_start, vocab_size) from a GGUF header."""
    import struct
    u32 = lambda: struct.unpack("<I", rb.take(4))[0]            # noqa: E731
    u64 = lambda: struct.unpack("<Q", rb.take(8))[0]            # noqa: E731
    if rb.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = u32()
    if version < 2:
        raise ValueError(f"GGUF version {version} isn't supported")
    n_tensors, n_kv = u64(), u64()
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def string():
        return rb.take(u64()).decode("utf-8", "replace")

    def value(t, keep=True):
        if t == 8:
            return string()
        if t == 9:
            it, n = u32(), u64()
            if not keep or n > 64:                       # big arrays (token lists): skip, remember the length
                if it in size:
                    rb.take(size[it] * n)
                else:
                    for _ in range(n):
                        value(it, keep=False)
                return {"__array_len__": n}
            return [value(it) for _ in range(n)]
        return struct.unpack(fmt[t], rb.take(size[t]))[0]
    meta, vocab = {}, None
    for _ in range(n_kv):
        k = string()
        t = u32()
        v = value(t)
        if isinstance(v, dict) and "__array_len__" in v:
            if k == "tokenizer.ggml.tokens":
                vocab = v["__array_len__"]
            continue
        meta[k] = v
    infos = []
    for _ in range(n_tensors):
        name = string()
        dims = [u64() for _ in range(u32())]
        infos.append((name, dims, u32(), u64()))
    align = int(meta.get("general.alignment", 32))
    data_start = (rb.pos + align - 1) // align * align
    return meta, infos, data_start, vocab


def gguf_origin_config(meta: dict, card_base_models=(), local_only: bool = False):
    """The architecture of the Hugging Face model a GGUF was converted from: its config.json, found via the GGUF's
    own metadata (general.source.repo_url, general.base_model.N.repo_url) or the repo card's base_model. Used only
    if its hidden size / layer count match the GGUF, so a fine-tune with another shape isn't mistaken for it.
    -> (config dict, origin repo) or (None, None)."""
    from huggingface_hub import hf_hub_download
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    arch = meta.get("general.architecture", "")
    hidden, layers = meta.get(f"{arch}.embedding_length"), meta.get(f"{arch}.block_count")
    cands = [meta.get("general.source.repo_url")] + [meta.get(f"general.base_model.{i}.repo_url")
                                                      for i in range(int(meta.get("general.base_model.count", 0) or 0))]
    cands = [c.split("huggingface.co/", 1)[1].strip("/") for c in cands if isinstance(c, str) and "huggingface.co/" in c]
    cands += [c for c in (card_base_models or []) if isinstance(c, str)]
    seen = set()
    for repo in cands:
        if repo in seen or repo.count("/") != 1:
            continue
        seen.add(repo)
        try:
            cfg = json.loads(Path(hf_hub_download(repo, "config.json", local_files_only=local_only)).read_text())
        except Exception:
            continue
        for c in (cfg.get("text_config"), cfg):           # the GGUF usually holds the language model only
            if not isinstance(c, dict) or c.get("model_type") not in CONFIG_MAPPING:
                continue
            h, n = c.get("hidden_size"), c.get("num_hidden_layers")
            if hidden and h and h != hidden:
                continue
            if layers and n and abs(n - layers) > 1:      # GGUFs may add a multi-token-prediction layer
                continue
            return dict(c), repo
    return None, None


class HubGGUFSource(ModelSource):
    """A GGUF repo on the Hub: one quantisation's header read with range requests (split files merged)."""
    kind = "huggingface-gguf"
    byte_source = False

    PREFER = ("Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0", "Q6_K", "Q4_0", "BF16", "F16")

    def __init__(self, repo_id: str, revision: str | None, repo_files: list[str], sha: str | None, card_base_models=()):
        import re as _re

        import httpx
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers
        import gguf
        super().__init__(repo_id if not revision else f"{repo_id}@{revision}")
        self.repo_id, self.revision, self.sha = repo_id, revision, sha
        ggufs = [f for f in repo_files if f.endswith(".gguf") and "mmproj" not in f.lower()]
        if not ggufs:
            raise ValueError(f"{repo_id} has no model .gguf files")
        groups: dict = {}
        for f in ggufs:      # split models: name-00001-of-00003.gguf
            m = _re.match(r"(.+)-(\d{5})-of-(\d{5})\.gguf$", f)
            groups.setdefault(m.group(1) if m else f, []).append(f)
        pick = next((k for q in self.PREFER for k in groups if q.lower() in k.lower()), None) or sorted(groups)[0]
        self.files = sorted(groups[pick])
        self.quant = next((q for q in self.PREFER if q.lower() in pick.lower()), pick.rsplit("/", 1)[-1])
        tmo = float(os.environ.get("MODEL_VIZ_HTTP_TIMEOUT", "120"))
        self._client = httpx.Client(headers=build_hf_headers(), follow_redirects=True, timeout=httpx.Timeout(tmo, connect=15))
        self._url = lambda f: hf_hub_url(repo_id, f, revision=revision)
        self._qtype, self._dims = {}, {}
        meta_all, vocab = {}, None
        for f in self.files:
            url = self._url(f)
            rb = _RemoteBytes(lambda start, n, url=url: self._get(url, start, n))
            meta, infos, data_start, v = _parse_gguf_header(rb)
            if not meta_all:
                first_data_start = data_start
            meta_all = meta_all or meta
            vocab = vocab or v
            for name, dims, qt, off in infos:
                n = math.prod(dims)
                shape = tuple(int(x) for x in reversed(dims))
                try:
                    qtype = gguf.GGMLQuantizationType(qt)
                    block, tsize = gguf.GGML_QUANT_SIZES[qtype]
                    nbytes, dname = n // block * tsize, qtype.name
                except (ValueError, KeyError):           # a quant type newer than the installed gguf library
                    qtype, nbytes, dname = None, 0, f"GGML_TYPE_{qt}"
                self.tensors[name] = TensorMeta(name, dname, shape, f, data_start + off, nbytes)
                self._qtype[name], self._dims[name] = qtype, dims
        self.metadata = {k: v for k, v in meta_all.items() if not k.startswith("tokenizer.ggml.") or k in ("tokenizer.ggml.model", "tokenizer.ggml.pre")}
        # transformers reads a GGUF config from a file: give it the header in a sparse file of the real size
        # (APFS / ext4 store only the header bytes), so nothing but the header is downloaded
        import tempfile
        first = self.files[0]
        end = max(m.offset + m.nbytes for m in self.tensors.values() if m.file == first)
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
            tmp.write(self._get(self._url(first), 0, first_data_start))
            tmp.seek(max(end, first_data_start) - 1)
            tmp.write(b"\0")
        try:
            self.config, note = gguf_config(meta_all, tmp.name, card_base_models)
        finally:
            os.unlink(tmp.name)
        if note:
            self.inferred_note = note
        self.fingerprint = f"hf-gguf:{repo_id}@{sha}:{pick}"

    def _get(self, url, start, n):
        import httpx
        for attempt in range(3):                 # the Hub sometimes drops a connection: retry
            try:
                r = self._client.get(url, headers={"Range": f"bytes={start}-{start + n - 1}"})
                break
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError):
                if attempt == 2:
                    raise
        if r.status_code in (401, 403):
            raise PermissionError(f"{self.repo_id} is gated or private: accept its license and log in (huggingface-cli login).")
        r.raise_for_status()
        return r.content

    def is_stale(self) -> bool:
        return False

    def load(self, name, max_bytes):
        import gguf
        meta, qtype, dims = self.tensors[name], self._qtype[name], self._dims[name]
        if qtype is None:
            raise ValueError(f"{meta.dtype} is a quantisation type newer than the installed gguf library "
                             "(pip install -U gguf) so its values can't be decoded")
        ne0 = dims[0]                                         # ggml's innermost dimension = one row
        block, tsize = gguf.GGML_QUANT_SIZES[qtype]
        row_bytes = ne0 // block * tsize
        rows_total = meta.nbytes // max(1, row_bytes)
        rows = max(1, min(rows_total, max_bytes // max(1, row_bytes)))
        raw = self._get(self._url(meta.file), meta.offset, rows * row_bytes)
        data = np.frombuffer(raw, np.uint8).reshape(rows, row_bytes)
        if qtype in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
            arr = decode(raw, {"F32": "F32", "F16": "F16", "BF16": "BF16"}[qtype.name]).reshape(rows, ne0)
        else:
            arr = gguf.quants.dequantize(data, qtype).astype(np.float32).reshape(rows, ne0)
        sampled = rows < rows_total
        if not sampled:
            arr = arr.reshape(meta.shape)
        return arr, sampled


class HubConfigSource(ModelSource):
    """A Hub repo whose weights aren't safetensors (PyTorch .bin): the structure comes from the model rebuilt
    (weightless) from its config.json; values need the files downloaded."""
    kind = "huggingface-config"
    byte_source = False

    def __init__(self, repo_id: str, revision: str | None, repo_files: list[str], sha: str | None):
        import torch
        import transformers
        from huggingface_hub import hf_hub_download
        super().__init__(repo_id if not revision else f"{repo_id}@{revision}")
        self.repo_id, self.revision, self.sha = repo_id, revision, sha
        self.config = json.loads(Path(hf_hub_download(repo_id, "config.json", revision=revision)).read_text())
        self.weight_files = [f for f in repo_files if f.endswith((".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack"))]
        mt = self.config.get("model_type")
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        if mt not in CONFIG_MAPPING:
            raise ValueError(f"{repo_id} has no .safetensors weights and its architecture '{mt}' isn't built into "
                             "transformers, so its structure can't be read without downloading it")
        cfg = transformers.AutoConfig.for_model(mt, **{k: v for k, v in self.config.items() if k != "model_type"})
        cls = getattr(transformers, (self.config.get("architectures") or [""])[0], None)
        with torch.device("meta"):
            model = cls._from_config(cfg) if cls else transformers.AutoModel.from_config(cfg)
        dt = str(self.config.get("torch_dtype") or self.config.get("dtype") or "float32")
        st = {"float32": "F32", "float16": "F16", "bfloat16": "BF16"}.get(dt, "F32")
        size = {"F32": 4, "F16": 2, "BF16": 2}[st]
        for n, p in model.state_dict().items():
            self.tensors[n] = TensorMeta(n, st, tuple(p.shape), "(PyTorch .bin: not read)", 0, p.numel() * size)
        self.files = self.weight_files
        self.fingerprint = f"hf-config:{repo_id}@{sha}"
        self.structure_note = ("Structure from config.json (the weights are PyTorch .bin files, which can't be read "
                               "piece by piece over the network): download the model and open the folder to see values.")

    def is_stale(self) -> bool:
        return False

    def load(self, name, max_bytes):
        raise ValueError("This repo's weights are PyTorch .bin files, which can't be read piece by piece over the "
                         "network. Download it (e.g. huggingface-cli download …) and open the folder with "
                         "'Open from disk…' to see weight values.")


def _hub_fallback(repo: str, rev: str | None, err: Exception, sub: str | None = None) -> ModelSource:
    """No safetensors in the repo: Core ML (WhisperKit, …), CTranslate2 (faster-whisper, …), GGUF (headers over
    HTTP), or a .bin repo (structure from config.json)."""
    from huggingface_hub import HfApi, hf_hub_download

    from model_viz.formats import converted as cv
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    files = [s.rfilename for s in (info.siblings or [])]
    sizes = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
    base = getattr(info.card_data, "base_model", None) if getattr(info, "card_data", None) else None
    base = [base] if isinstance(base, str) else list(base or [])
    if any(".mlmodelc/" in f for f in files):
        comps = {}
        for f in files:
            m = re.match(r"(.*?)([^/]+)\.mlmodelc/model\.mil$", f)
            if m:
                comps.setdefault(m.group(1).rstrip("/"), {})[m.group(2)] = f"{m.group(1)}{m.group(2)}.mlmodelc"
        variants = sorted(comps)
        if sub:
            if sub.strip("/") not in comps:
                raise ValueError(f"{repo} has no Core ML variant '{sub}'. Variants: {', '.join(variants)}")
            variant = sub.strip("/")
        else:                                              # the smallest variant by default
            variant = min(variants, key=lambda v: sum(sz for f, sz in sizes.items() if f.startswith(v + "/")))
        read_text = lambda rel: Path(hf_hub_download(repo, rel, revision=rev)).read_text(encoding="utf-8", errors="replace")  # noqa: E731
        fetchers = {}

        def fetch_for(rel):
            if rel not in fetchers:
                fetchers[rel] = cv._http_fetcher(repo, rel, rev)
            return fetchers[rel]
        src = cv.CoreMLSource(f"{repo}/{variant}" if len(variants) > 1 else repo, variant, comps[variant], read_text,
                              fetch_for, variants, f"hf-coreml:{repo}@{info.sha}:{variant}", kind="huggingface-coreml")
        src.repo_id, src.revision, src.sha = repo, rev, info.sha
        return src
    bins = [f for f in files if f.endswith("model.bin")]
    if bins:
        fetch = cv._http_fetcher(repo, bins[0], rev)
        if cv.is_ct2(fetch(0, 64)):
            readme = ""
            if "README.md" in files:
                readme = Path(hf_hub_download(repo, "README.md", revision=rev)).read_text(errors="replace")
            src = cv.CT2Source(repo, fetch, sizes.get(bins[0]), bins[0], base + cv._hub_ids(readme),
                               f"hf-ct2:{repo}@{info.sha}", kind="huggingface-ct2")
            src.repo_id, src.revision, src.sha = repo, rev, info.sha
            return src
    if any(f.endswith(".gguf") for f in files):
        return HubGGUFSource(repo, rev, files, info.sha, base)
    if "config.json" in files:
        return HubConfigSource(repo, rev, files, info.sha)
    raise err


def _local_converted(path: Path, files: list) -> ModelSource | None:
    """A local CTranslate2 folder (model.bin with a CTranslate2 header) or Core ML components (*.mlmodelc)."""
    from model_viz.formats import converted as cv
    if not path.is_dir():
        return None
    comps = {f.name[: -len(".mlmodelc")]: f.name for f in files if f.is_dir() and f.name.endswith(".mlmodelc") and (f / "model.mil").exists()}
    if comps:
        root = path
        return cv.CoreMLSource(str(path), path.name, comps, lambda rel: (root / rel).read_text(errors="replace"),
                               lambda rel: cv._file_fetcher(root / rel), (), None, kind="local-coreml")
    mb = path / "model.bin"
    if mb.exists() and cv.is_ct2(mb.open("rb").read(64)):
        readme = (path / "README.md").read_text(errors="replace") if (path / "README.md").exists() else ""
        src = cv.CT2Source(str(path), cv._file_fetcher(mb), mb.stat().st_size, "model.bin", cv._hub_ids(readme), None,
                           kind="local-ct2")
        src._local_fingerprint([mb])
        return src
    return None


def open_source(spec: str) -> ModelSource:
    """`spec` is a local path, or a Hugging Face repo id like `org/name` or `org/name@revision`."""
    spec = spec.strip()
    path = Path(spec).expanduser()
    if path.exists():
        if path.is_dir() and find_orbax_dir(path) is not None:
            return OrbaxCheckpoint(path)
        if path.is_file() and path.suffix == ".pt2":
            return Pt2Program(path)
        if path.is_file() and path.suffix == ".onnx":
            return OnnxSource(path)
        if path.is_file() and path.suffix == ".gguf":
            return GGUFSource(path)
        files = [path] if path.is_file() else list(path.iterdir())
        local = _local_converted(path, files)
        if local is not None:
            return local
        if any(f.suffix == ".safetensors" for f in files):
            return LocalSafetensors(path)
        if any(f.suffix in (".bin", ".pt", ".pth") for f in files):
            return TorchCheckpoint(path)
        if any(f.suffix == ".pt2" for f in files):
            return Pt2Program(next(f for f in files if f.suffix == ".pt2"))
        if any(f.suffix == ".onnx" for f in files):
            return OnnxSource(next(f for f in files if f.suffix == ".onnx"))
        ggufs = [f for f in files if f.suffix == ".gguf"]
        if len(ggufs) == 1:
            return GGUFSource(ggufs[0])
        if ggufs:
            raise ValueError(f"{path} has {len(ggufs)} GGUF files; open one of them directly")
        raise ValueError(f"No .safetensors / .bin / .pt / .pth / .pt2 / .onnx / Orbax weights found at {path}")
    if spec.startswith(("/", "~", ".")):
        raise ValueError(f"Path not found: {spec}")
    repo, _, rev = spec.removeprefix("hf:").partition("@")
    sub = None
    if repo.count("/") >= 2:                 # org/name/subfolder: a variant inside a repo (e.g. WhisperKit)
        org, name, sub = repo.split("/", 2)
        repo = f"{org}/{name}"
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    try:
        try:
            return HuggingFaceSource(repo, rev or None)
        except ValueError as e:
            if "no .safetensors weights" not in str(e):
                raise
            return _hub_fallback(repo, rev or None, e, sub)
    except GatedRepoError as e:      # same clear message wherever the 401 / 403 happens
        raise PermissionError(f"{repo} is gated: accept its license on huggingface.co/{repo} and run "
                              "`huggingface-cli login` (or set HF_TOKEN).") from e
    except RepositoryNotFoundError as e:
        raise PermissionError(f"{repo} doesn't exist on Hugging Face, or it's private: check the name, or log in "
                              "with `huggingface-cli login` (or set HF_TOKEN) if you have access.") from e
