"""Cancellable Hugging Face downloads with progress.

A download runs `huggingface_hub.snapshot_download` in a child process, so it can be stopped at any
moment (terminating a thread inside the server isn't possible). Hugging Face keeps the partial files
(*.incomplete) in its cache, so starting the same download again resumes where it stopped.

  ensure_downloaded(spec, label, should_cancel=None, include_code=False) -> local folder (blocks)
  active() -> progress of running downloads
  cancel(spec) -> stop the download of that repo
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# what loading a model for text generation needs (weights, config, tokenizer, chat template)
PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken"]


class DownloadCancelled(RuntimeError):
    pass


class _Download:
    def __init__(self, spec: str, label: str):
        self.spec, self.label = spec, label
        self.started = time.time()
        self.total = None          # bytes to fetch (from the Hub file list), if known
        self.base = 0              # bytes already in the cache when we started
        self.cache_dir: Path | None = None
        self.proc: subprocess.Popen | None = None
        self.cancelled = False

    def done_bytes(self) -> int:
        if not self.cache_dir or not self.cache_dir.exists():
            return 0
        return sum(f.stat().st_size for f in self.cache_dir.glob("blobs/*") if f.is_file())

    def info(self) -> dict:
        now = self.done_bytes()
        got = max(0, now - self.base)
        need = None if self.total is None else max(0, self.total - self.base)
        return {"spec": self.spec, "label": self.label, "seconds": round(time.time() - self.started, 1),
                "bytes": got, "total": need, "fraction": (min(1.0, got / need) if need else None)}


_active: dict[str, _Download] = {}
_lock = threading.Lock()


def _is_local(spec: str) -> bool:
    return Path(spec).expanduser().exists()


def _split(spec: str):
    repo, _, rev = spec.partition("@")
    return repo, rev or None


def _plan(d: _Download, repo: str, rev, patterns):
    """Total size of the files to fetch, and where the Hub cache keeps this repo's blobs."""
    from fnmatch import fnmatch

    from huggingface_hub import HfApi, constants
    try:
        info = HfApi().model_info(repo, revision=rev, files_metadata=True)
        d.total = sum((s.size or 0) for s in info.siblings or []
                      if any(fnmatch(s.rfilename.rsplit("/", 1)[-1], p) for p in patterns))
    except Exception:
        d.total = None
    d.cache_dir = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    d.base = d.done_bytes()


def ensure_downloaded(spec: str, label: str = "", should_cancel=None, include_code: bool = False) -> str:
    """Download `spec` (repo or repo@revision) into the Hugging Face cache and return its local folder.
    Local paths are returned unchanged. Raises DownloadCancelled if cancelled (by `cancel(spec)` or
    when `should_cancel()` becomes true)."""
    if _is_local(spec):
        return str(Path(spec).expanduser())
    repo, rev = _split(spec)
    patterns = PATTERNS + (["*.py"] if include_code else [])
    with _lock:
        if spec in _active:
            raise RuntimeError(f"{spec} is already being downloaded")
        d = _Download(spec, label or spec)
        _active[spec] = d
    try:
        _plan(d, repo, rev, patterns)
        code = ("import sys, json; from huggingface_hub import snapshot_download; "
                "a = json.loads(sys.argv[1]); print(snapshot_download(a['repo'], revision=a['rev'], allow_patterns=a['p']))")
        import json
        d.proc = subprocess.Popen([sys.executable, "-c", code, json.dumps({"repo": repo, "rev": rev, "p": patterns})],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=os.environ.copy())
        while d.proc.poll() is None:
            if d.cancelled or (should_cancel and should_cancel()):
                d.cancelled = True
                d.proc.terminate()
                try:
                    d.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    d.proc.kill()
                raise DownloadCancelled(f"Download of {spec} cancelled (the part already downloaded is kept; "
                                        "starting again resumes it)")
            time.sleep(0.3)
        out, err = d.proc.communicate()
        if d.proc.returncode != 0:
            msg = (err or "").strip().splitlines()
            tail = next((m for m in reversed(msg) if m.strip()), "unknown error")
            if "401" in tail or "403" in tail or "Gated" in tail or "gated" in tail:
                raise PermissionError(f"{repo} is gated or private: accept its license on huggingface.co and run "
                                      "`huggingface-cli login` (or set HF_TOKEN).")
            raise RuntimeError(f"Download of {spec} failed: {tail[-300:]}")
        return out.strip().splitlines()[-1]
    finally:
        with _lock:
            _active.pop(spec, None)


def active() -> list[dict]:
    with _lock:
        items = list(_active.values())
    return [d.info() for d in items]


def cancel(spec: str) -> bool:
    with _lock:
        d = _active.get(spec.strip())
    if d is None:
        return False
    d.cancelled = True
    return True
