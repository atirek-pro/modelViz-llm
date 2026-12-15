"""Run modelViz-llm on Google Colab (or any Jupyter host with a GPU).

    from model_viz import colab
    colab.setup()            # models + outputs on Google Drive (persist across sessions), HF token from Secrets
    server = colab.launch()  # starts the app in the background, shows a link through Colab's port proxy
    ...
    colab.stop(server)

Everything runs on the notebook's GPU: steering, activations, patching, tuning (QLoRA uses bitsandbytes on
NVIDIA). The app is only reachable through Colab's authenticated proxy (it binds to 127.0.0.1).
"""

from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
from pathlib import Path


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def setup(models_root: str | None = None, use_drive: bool = True, hf_token_secret: str = "HF_TOKEN") -> Path:
    """Choose where models, datasets and tuning outputs go, before any model library is imported.

    models_root  explicit folder; otherwise Google Drive (MyDrive/ai-models) when use_drive, else /content/ai-models
    hf_token_secret  name of a Colab secret holding a Hugging Face token (for gated models); skipped if absent
    """
    if "model_viz.core.storage" in sys.modules and not models_root and os.environ.get("MODELS_ROOT"):
        return Path(os.environ["MODELS_ROOT"])
    if "model_viz.core.storage" in sys.modules:
        raise RuntimeError("call colab.setup() before importing other model_viz modules (Runtime > Restart, then run it first)")
    if models_root:
        root = Path(models_root).expanduser()
    elif in_colab() and use_drive:
        from google.colab import drive
        drive.mount("/content/drive")
        root = Path("/content/drive/MyDrive/ai-models")
    else:
        root = Path("/content/ai-models") if in_colab() else Path.home() / "ai-models"
    root.mkdir(parents=True, exist_ok=True)
    os.environ["MODELS_ROOT"] = str(root)
    os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:1/0")      # no Redis on Colab: in-memory cache
    if in_colab() and hf_token_secret and not os.environ.get("HF_TOKEN"):
        try:
            from google.colab import userdata
            tok = userdata.get(hf_token_secret)
            if tok:
                os.environ["HF_TOKEN"] = tok
        except Exception:                      # secret not set or notebook access not granted: public models only
            pass
    return root


def gpu() -> dict:
    """The accelerator the app will use (and the memory-based model-size limits)."""
    from model_viz.core import hardware
    info = dict(hardware.info())
    info["memory_gb"] = round(info.pop("memory_bytes") / 2**30, 1)
    info["bitsandbytes"] = hardware.bnb_available()[0]
    info["max_params_billion"] = {k: round(hardware.max_params(k) / 1e9, 1)
                                  for k in ("inference", "lora", "qlora", "full")}
    return info


def launch(port: int = 8000, window: str = "link", height: int = 900, timeout: float = 120, tunnel: bool = False,
           local_ui: str = "http://127.0.0.1:8000"):
    """Start the app in a background thread and show it.

    window   "link" (opens in a new browser tab through Colab's proxy), "embed" (inside the notebook) or "none"
    tunnel   also expose it over a Cloudflare quick tunnel (public HTTPS address + random access token), so the
             modelViz-llm page on your own computer can use this GPU: click the GPU chip > Connect to a remote GPU,
             or open the printed link. Requests without the token are refused.
    local_ui where your own modelViz-llm page runs (for the printed connect link)
    Returns the uvicorn server; pass it to stop().
    """
    if "MODELS_ROOT" not in os.environ:
        setup()
    token = None
    if tunnel:
        import secrets
        if "model_viz.api.app" in sys.modules and not os.environ.get("MODEL_VIZ_TOKEN"):
            raise RuntimeError("tunnel=True must be the first launch in this runtime (Runtime > Restart, then run it)")
        token = os.environ.setdefault("MODEL_VIZ_TOKEN", secrets.token_urlsafe(24))
    import uvicorn
    config = uvicorn.Config("model_viz.api.app:app", host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True, name="model-viz")
    thread.start()
    url = f"http://127.0.0.1:{port}"
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"{url}/api/storage", timeout=2)
            break
        except Exception:
            if not thread.is_alive() or time.time() - t0 > timeout:
                raise RuntimeError(f"the app didn't start on port {port} (is the port already in use?)")
            time.sleep(0.5)
    if tunnel:
        public = _start_tunnel(port)
        server._tunnel_url = public
        link = f"{local_ui.rstrip('/')}/?remote={public}&token={token}"
        print("Remote access for your own modelViz-llm page:\n"
              f"  address: {public}\n  token:   {token}\n"
              f"  one-click (with your modelViz-llm running locally): {link}\n"
              "Anyone with both the address and the token can use this runtime: don't share them.")
    if in_colab() and window != "none":
        from google.colab import output
        if window == "embed":
            output.serve_kernel_port_as_iframe(port, height=height)
        else:
            output.serve_kernel_port_as_window(port, anchor_text="Open modelViz-llm (runs on this Colab GPU)")
    else:
        print(f"modelViz-llm is running at {url}")
    server._thread = thread
    return server


def _start_tunnel(port: int, timeout: float = 90) -> str:
    """Cloudflare quick tunnel (no account): downloads cloudflared on this machine if needed; returns the https URL."""
    import re
    import shutil
    import stat
    import subprocess
    exe = shutil.which("cloudflared")
    if not exe:
        import platform
        arch = {"x86_64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine(), "amd64")
        exe = str(Path("/tmp/cloudflared"))
        if not Path(exe).exists():
            url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
            urllib.request.urlretrieve(url, exe)
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IEXEC)
    proc = subprocess.Popen([exe, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    for line in proc.stdout:
        m = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", line)
        if m:
            _TUNNELS.append(proc)
            threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()   # keep draining logs
            return m.group(0)
        if time.time() - t0 > timeout:
            break
    proc.terminate()
    raise RuntimeError("the Cloudflare tunnel didn't start (no address within 90 s)")


_TUNNELS: list = []


def stop(server) -> None:
    for p in _TUNNELS:
        p.terminate()
    _TUNNELS.clear()
    server.should_exit = True
    thread = getattr(server, "_thread", None)
    if thread is not None:
        thread.join(timeout=15)
