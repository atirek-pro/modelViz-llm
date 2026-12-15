"""Caching for expensive results.

  Redis (REDIS_URL, default redis://127.0.0.1:6379/0) when it is reachable, an
  in-process LRU otherwise, so the app never depends on Redis being up.

What is cached (JSON, zlib-compressed, namespaced "mv:v1:"):
  headers:<fp>        tensor names / shapes / dtypes of a model (skips the header downloads)
  model:<fp>          layer tree + summary
  graph:<fp>          traced data-flow graph
  stats:<fp>:<tensor> tensor statistics, histogram, heatmap
  diff:<fpA>:<fpB>    model comparison
  hub:<query>         Hugging Face search results (short TTL)

<fp> is a fingerprint of the exact model version: the Hugging Face commit sha, or
for local files their names, sizes and modification times. A changed model
therefore never serves stale results.

Large tensor bytes downloaded from the Hub go to a disk cache on the SSD instead
(TensorDiskCache, LRU by access time, size-limited).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path

def _code_version() -> str:
    """Hash of the code that produces cached results (architecture, formats, engine): a code change invalidates
    old trees / graphs / stats automatically instead of serving results computed by older code."""
    root = Path(__file__).resolve().parent.parent
    h = hashlib.sha1()
    for sub in ("architecture", "formats", "core"):
        for f in sorted((root / sub).glob("*.py")):
            h.update(f.read_bytes())
    return h.hexdigest()[:10]


PREFIX = f"mv:v5:{_code_version()}:"
DEFAULT_TTL = 30 * 24 * 3600


class _Memory:
    def __init__(self, max_items: int = 512):
        self.d: OrderedDict = OrderedDict()
        self.max = max_items
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is None:
                return None
            exp, data = v
            if exp and exp < time.time():
                del self.d[k]
                return None
            self.d.move_to_end(k)
            return data

    def set(self, k, data, ttl):
        with self.lock:
            self.d[k] = (time.time() + ttl if ttl else 0, data)
            self.d.move_to_end(k)
            while len(self.d) > self.max:
                self.d.popitem(last=False)

    def delete_prefix(self, p):
        with self.lock:
            for k in [k for k in self.d if k.startswith(p)]:
                del self.d[k]

    def keys(self):
        return len(self.d)


class Cache:
    def __init__(self):
        self.redis = None
        self.mem = _Memory()
        self.hits = self.misses = 0
        url = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
        if os.environ.get("MODEL_VIZ_CACHE", "on") == "off":
            self.backend = "off"
            return
        try:
            import redis
            r = redis.Redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=2)
            r.ping()
            self.redis, self.backend, self.url = r, "redis", url
        except Exception:
            self.backend = "memory"

    def get_json(self, key: str):
        if self.backend == "off":
            return None
        k = PREFIX + key
        try:
            raw = self.redis.get(k) if self.redis else self.mem.get(k)
        except Exception:          # Redis went away: degrade to memory
            self.redis, self.backend = None, "memory"
            raw = self.mem.get(k)
        if raw is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(zlib.decompress(raw))

    def set_json(self, key: str, value, ttl: int = DEFAULT_TTL):
        if self.backend == "off":
            return
        k = PREFIX + key
        try:
            raw = zlib.compress(json.dumps(value, separators=(",", ":"), allow_nan=False).encode(), 6)
        except ValueError:
            return                 # NaN / inf in the value (e.g. stats of a broken tensor): don't cache it
        try:
            if self.redis:
                self.redis.set(k, raw, ex=ttl)
            else:
                self.mem.set(k, raw, ttl)
        except Exception:
            self.redis, self.backend = None, "memory"
            self.mem.set(k, raw, ttl)

    def cached(self, key: str, compute, ttl: int = DEFAULT_TTL):
        v = self.get_json(key)
        if v is None:
            v = compute()
            self.set_json(key, v, ttl)
        return v

    def info(self) -> dict:
        out = {"backend": self.backend, "hits": self.hits, "misses": self.misses}
        try:
            if self.redis:
                i = self.redis.info()
                out.update(url=self.url, keys=sum(1 for _ in self.redis.scan_iter(PREFIX + "*", count=1000)),
                           memory=i.get("used_memory_human"), redis_version=i.get("redis_version"))
            else:
                out.update(keys=self.mem.keys())
        except Exception as e:
            out["error"] = str(e)
        out["disk"] = tensor_disk_cache.info()
        return out

    def clear(self):
        if self.redis:
            for k in self.redis.scan_iter(PREFIX + "*", count=1000):
                self.redis.delete(k)
        self.mem.delete_prefix(PREFIX)
        tensor_disk_cache.clear()


def fingerprint_files(paths: list[Path]) -> str:
    h = hashlib.sha1()
    for p in sorted(paths, key=str):
        try:
            st = p.stat()
            h.update(f"{p}|{st.st_size}|{int(st.st_mtime)}".encode())
        except FileNotFoundError:
            h.update(str(p).encode())
    return h.hexdigest()[:16]


class TensorDiskCache:
    """Raw tensor bytes fetched over HTTP, kept on the SSD (LRU by access time)."""

    def __init__(self):
        self.root = None
        self.limit = int(float(os.environ.get("MODEL_VIZ_TENSOR_CACHE_GB", "20")) * 2**30)

    def _dir(self):
        if self.root is None:
            from model_viz.core.storage import MODELS_ROOT
            self.root = MODELS_ROOT / "cache" / "tensors"
            self.root.mkdir(parents=True, exist_ok=True)
        return self.root

    def _path(self, key: str) -> Path:
        return self._dir() / (hashlib.sha1(key.encode()).hexdigest() + ".bin")

    def get(self, key: str) -> bytes | None:
        p = self._path(key)
        if not p.exists():
            return None
        os.utime(p)                 # mark as recently used
        return p.read_bytes()

    def put(self, key: str, data: bytes):
        p = self._path(key)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
        self._evict()

    def _evict(self):
        files = sorted(self._dir().glob("*.bin"), key=lambda f: f.stat().st_mtime)
        total = sum(f.stat().st_size for f in files)
        while files and total > self.limit:
            f = files.pop(0)
            total -= f.stat().st_size
            f.unlink(missing_ok=True)

    def info(self) -> dict:
        try:
            files = list(self._dir().glob("*.bin"))
            return {"path": str(self._dir()), "files": len(files),
                    "bytes": sum(f.stat().st_size for f in files), "limit_bytes": self.limit}
        except Exception as e:
            return {"error": str(e)}

    def clear(self):
        for f in self._dir().glob("*.bin"):
            f.unlink(missing_ok=True)


tensor_disk_cache = TensorDiskCache()
cache = Cache()
