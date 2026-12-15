"""The FastAPI app: every router under /api, the frontend (static/) at /.

Run:  python -m model_viz            (then open http://127.0.0.1:8000)
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from model_viz.api import (
    deps,  # noqa: F401  (configures storage before anything loads models)
)
from model_viz.api.routes import (  # noqa: E402
    analysis,
    experiments,
    models,
    ops,
    steering,
    system,
    tuning,
)

app = FastAPI(title="modelViz-llm")
for r in (models, system, steering, analysis, tuning, ops, experiments):
    app.include_router(r.router)


# ---------------------------------------------------------------------------
# Remote use (e.g. a Colab GPU behind a tunnel): with MODEL_VIZ_TOKEN set, every /api request must carry the
# token (header X-ModelViz-Token, or Authorization: Bearer), and only pages served from this computer's own
# address (localhost) may call it from another origin.
# ---------------------------------------------------------------------------
import hmac  # noqa: E402
import os  # noqa: E402

from fastapi import Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402


@app.middleware("http")
async def require_token(request: Request, call_next):
    token = os.environ.get("MODEL_VIZ_TOKEN")
    if token and request.url.path.startswith("/api/") and request.method != "OPTIONS":
        given = request.headers.get("x-modelviz-token") or request.headers.get("authorization", "").removeprefix("Bearer ")
        if not hmac.compare_digest(given or "", token):
            return JSONResponse({"detail": "This modelViz-llm server needs its access token (Connect to a remote GPU)."}, 401)
    return await call_next(request)


if os.environ.get("MODEL_VIZ_TOKEN"):
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?",
                       allow_methods=["*"], allow_headers=["X-ModelViz-Token", "Authorization", "Content-Type"])

app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent.parent / "static", html=True), name="static")
