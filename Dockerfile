# syntax=docker/dockerfile:1
# modelViz-llm: Rust core (PyO3) + Python server, in one image.
#
#   docker compose up --build                                        -> CPU (Mac / any machine)
#   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build   -> NVIDIA GPU
#
# Stage 1 compiles the Rust extension into a Python wheel; stage 2 is the runtime.
# Note: on macOS, Docker runs Linux in a VM without access to the Apple GPU, so
# steering / tuning inside the container use the CPU. Run `python -m model_viz`
# natively when you want the M-series GPU (the Rust core is optional there).

########## 1. Rust core -> wheel ##########
FROM rust:1-slim-bookworm AS rust-build
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-dev \
    && rm -rf /var/lib/apt/lists/*
# uv (Astral's installer), pinned; uvx runs maturin without a separate virtualenv
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/
WORKDIR /src
COPY rust/model_viz_core/ ./
RUN UV_NO_CACHE=1 uvx --python python3 --from "maturin>=1.7,<2" maturin build --release --compatibility off --out /wheels

########## 2. Runtime ##########
FROM python:3.12-slim-bookworm AS runtime
# Dependencies come from pyproject.toml + uv.lock. CPU PyTorch by default; the GPU compose file passes
# "--extra cuda --extra nvidia" (CUDA wheels bundle their CUDA libraries: no CUDA base image needed)
ARG UV_EXTRAS="--extra torch --extra formats --extra cache"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1 \
    UV_COMPILE_BYTECODE=0 \
    UV_PROJECT_ENVIRONMENT=/usr/local \
    MODELS_ROOT=/models \
    MODEL_VIZ_ALLOW_REMOTE_CODE=1 \
    XDG_CACHE_HOME=/tmp/.cache \
    CUDA_CACHE_PATH=/tmp/.nv \
    TRITON_CACHE_DIR=/tmp/.triton \
    MPLCONFIGDIR=/tmp/.mpl

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /app
# exactly the locked versions, installed into the image's Python (the app itself is copied below)
COPY pyproject.toml uv.lock README.md ./
COPY rust/model_viz_core/pyproject.toml ./rust/model_viz_core/pyproject.toml
RUN uv sync --frozen --no-dev --no-install-project ${UV_EXTRAS}
COPY --from=rust-build /wheels/*.whl /tmp/wheels/
RUN uv pip install /tmp/wheels/*.whl && rm -rf /tmp/wheels

RUN useradd --create-home --uid 1000 viz
COPY --chown=viz:viz model_viz/ ./model_viz/
USER viz
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/storage')"
CMD ["python", "-m", "model_viz", "--host", "0.0.0.0", "--port", "8000"]
