# modelViz-llm: build and run with Docker, or natively.
#   make up      build the image from the current code and start app + Redis, wait until ready
#   make gpu     the same on an NVIDIA GPU host (docker-compose.gpu.yml)
#   make down    stop the containers           make logs   follow the app's log
#   make status  container state + health      make native run without Docker (uv run model-viz)
#   make test    offline tests                 make e2e    browser test against a running app
#   make llama-cpp  fetch llama.cpp's GGUF converter (pinned to the installed llama.cpp build)
#   make install create / update .venv from pyproject.toml + uv.lock (uv sync)
#   make rust    the same, plus the Rust core (built by uv through maturin)
#   make publish MSG="…"  copy private main to the public repo as one commit (scripts/publish.sh)

COMPOSE     := docker compose
COMPOSE_GPU := docker compose -f docker-compose.yml -f docker-compose.gpu.yml
URL         := http://127.0.0.1:8000
PORT        ?= 8000

.PHONY: up gpu wait down logs status native test e2e llama-cpp install rust publish

up:
	$(COMPOSE) up -d --build
	@$(MAKE) --no-print-directory wait

gpu:
	$(COMPOSE_GPU) up -d --build
	@$(MAKE) --no-print-directory wait

wait:
	@printf "Waiting for $(URL) "; \
	for i in $$(seq 1 90); do \
	  if curl -sf $(URL)/api/storage >/dev/null 2>&1; then echo " ready: open $(URL)"; exit 0; fi; \
	  printf "."; sleep 2; \
	done; echo " not ready after 3 minutes; see: make logs"; exit 1

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f model-viz

status:
	$(COMPOSE) ps

native:
	uv run model-viz --port $(PORT)

test:
	uv run pytest -q

e2e:
	MODEL_VIZ_E2E_URL=$(URL) uv run pytest -q -m e2e

llama-cpp:
	uv run python -c "from model_viz.core.storage import configure_storage; configure_storage(required=False); \
	from model_viz.ops import model_ops; print(model_ops.fetch_llama_converter())"

EXTRAS ?= --extra torch --extra formats --extra cache --extra notebook

install:
	uv sync $(EXTRAS) --group dev

rust:
	uv sync $(EXTRAS) --extra rust --group dev

MSG ?= Update
publish:
	scripts/publish.sh "$(MSG)"
