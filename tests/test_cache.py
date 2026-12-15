"""Cache layer: memory fallback, fingerprints, tensor disk cache."""

import time

from model_viz.core.cache import Cache, TensorDiskCache, fingerprint_files


def test_memory_cache_round_trip():
    c = Cache()
    assert c.backend in ("memory", "redis")
    c.set_json("t:x", {"a": [1, 2, 3]})
    assert c.get_json("t:x") == {"a": [1, 2, 3]}
    assert c.cached("t:y", lambda: {"b": 1}) == {"b": 1}


def test_nan_values_are_not_cached():
    c = Cache()
    c.set_json("t:nan", {"v": float("nan")})
    assert c.get_json("t:nan") is None


def test_fingerprint_changes_when_file_changes(tmp_path):
    f = tmp_path / "w.bin"
    f.write_bytes(b"x")
    a = fingerprint_files([f])
    time.sleep(1.1)
    f.write_bytes(b"xy")
    assert fingerprint_files([f]) != a


def test_tensor_disk_cache_evicts_oldest(tmp_path):
    d = TensorDiskCache()
    d.root = tmp_path
    d.limit = 2500
    for i in range(4):
        d.put(f"k{i}", bytes(1000))
        time.sleep(0.02)
    assert d.get("k0") is None and d.get("k3") == bytes(1000)
