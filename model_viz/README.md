# modelViz-llm

Explore, steer and fine-tune LLMs in the browser: from the module graph and the
traced data flow down to individual weight values.

## Run

**Docker** (Rust core included, model code isolated, CPU only):

```bash
docker compose up --build      # then open http://127.0.0.1:8000
```

**Native** (uses the Apple-Silicon GPU for steering and tuning):

```bash
pip install -r model_viz/requirements.txt
pip install maturin && (cd rust/model_viz_core && maturin build --release && pip install target/wheels/*.whl)   # Rust core
python -m model_viz            # then open http://127.0.0.1:8000
```

**NVIDIA GPU** (Linux / WSL2 with the NVIDIA Container Toolkit):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Type to **search Hugging Face** (suggestions appear as you type), click **Open from disk…**
to browse your drives for a model folder or file, or paste a repo id / local path:

| Source | Weights view | Data flow | Steering / tuning |
|---|---|---|---|
| Hugging Face repo (safetensors) | ✓ (headers only, no download) | ✓ traced | ✓ |
| Local folder: safetensors + config.json | ✓ | ✓ traced | ✓ |
| Local PyTorch `.bin` / `.pt` / `.pth` | ✓ | – (no model code) | – |
| `.pt2` (torch.export) | ✓ | ✓ read from the file | – |
| `.onnx` | ✓ | ✓ read from the file | – |
| `.gguf` (any quantisation, incl. K-quants) | ✓ (decoded with llama.cpp's reference) | ✓ from the GGUF metadata (Llama / Qwen2 / Mistral / Gemma) | – |
| Orbax (JAX/Flax Gemma, Tunix checkpoints) | ✓ | ✓ config inferred from shapes | – |
| Repo with custom code (`auto_map`) | ✓ | ✓ after opt-in, Docker only | ✓ after opt-in |

In Docker, local paths are seen from inside the container: the SSD is mounted
read-only at `/ssd`, so use e.g. `/ssd/Downloads/my-model`.

Gated models (Gemma, Llama): accept the license on huggingface.co, then
`huggingface-cli login` (native) or `HF_TOKEN=... docker compose up` (Docker).

## Storage: everything on the external SSD

`model_viz/core/storage.py` points all model caches at
`$MODELS_SSD/ai-models` (set in `.env`) **before** any model library loads:

| Folder | Contents |
|---|---|
| `huggingface/` | Hugging Face downloads (HF_HOME) |
| `kagglehub/` | Kaggle downloads (Gemma Flax weights) |
| `torch/` | PyTorch hub |
| `datasets/` | uploaded tuning datasets |
| `tuning/<job>/` | tuning jobs: `job.json`, `checkpoints/checkpoint-N/`, `checkpoints/final/` |
| `checkpoints/` | `train_qlora.py` (JAX) outputs |
| `merged/`, `edited/`, `gguf/` | merged / blended models, saved weight edits, GGUF exports |
| `steering/` | saved steering vectors and the last session's weight edits |
| `cache/tensors/` | downloaded tensor bytes (LRU, 20 GB by default: `MODEL_VIZ_TENSOR_CACHE_GB`) |
| `redis/` | Redis data (the shared cache) |

If the SSD isn't plugged in, the app refuses to start rather than filling the
internal disk. Override with `MODELS_SSD=/Volumes/<name>` or `MODELS_ROOT=<folder>`.

## Tabs

- **Modules**: module hierarchy with repeated blocks collapsed.
- **Data flow**: the computation graph: residual connections (dashed), attention
  matmul/softmax, rotary embeddings, activations. Vision-language models (Gemma 3)
  are traced with a dummy image too, so the vision tower and projector appear.
  Blocks with identical structure share one layout, so "Expand all" has no size limit.
- **Parameters**: parameters by component type, per-block breakdown, every tensor.
- **Activations**: the tokenizer view (works without weights), and one forward pass of a
  prompt read at every layer: the logit lens (what each layer would predict next), how sure
  each layer is of the final answer, and attention maps per layer / head.
- **Steering**: activation steering (contrastive activation addition). Give
  examples for and against a concept, pick one layer or several (`6-8`, `4,6,8`), and
  compare generations with and without the steering vector (strength 1.0 = one typical
  activation norm). Vectors can be saved and loaded. **Weight editing** in the same tab:
  switch off attention heads, zero neurons, scale / add noise / set values, live and
  undoable; edits are remembered between sessions and the edited model can be saved.
- **Tuning**: local version of Google's
  [open-model tuning](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/open-model-tuning):
  - datasets: JSONL in the same three formats (`prompt`/`completion`, chat `messages`,
    `systemInstruction` + `contents[].parts[]`), validated line by line;
  - tasks: supervised fine-tuning, distillation (teacher → student: teacher-written answers
    or logit matching), preference tuning (DPO: `{"prompt", "chosen", "rejected"}`);
  - modes: LoRA, full fine-tuning, QLoRA (bitsandbytes on NVIDIA, built-in 4-bit NF4
    everywhere else); size limits come from the actual GPU / RAM;
  - evaluation: validation perplexity before → after, and reference / base / tuned answers
    side by side; resume from any earlier checkpoint;
  - loss on completion / assistant tokens only; live training + validation loss;
  - one checkpoint per epoch (newest 10 kept) and `checkpoints/final/` (merged,
    directly loadable, plus `adapter/` for LoRA), like Google's output layout;
  - per-layer chart of how much LoRA changed the weights, base-vs-tuned comparison,
    and "Open tuned model" to inspect it in every other tab.
- **Compare**: diff two models tensor by tensor (base vs tuned / edited / merged, or any
  two checkpoints of one architecture): change per layer, most-changed tensors, and a
  heatmap of where inside a matrix the change happened.
- **Merge & export**:
  - merge a LoRA / QLoRA adapter into its base, one tensor at a time from the
    original full-precision weights (tuning jobs use this for `final/`, so models of
    any size keep the base-vs-tuned comparison);
  - blend models: linear, task arithmetic, SLERP, TIES;
  - export to GGUF (Q8_0 / Q4_0 / F16, plus Q4_K_M / Q5_K_M / Q6_K / IQ4_XS via llama.cpp's
    `llama-quantize` when installed; with tokenizer and chat template) for
    llama.cpp / Ollama, and test the file with llama.cpp from the UI (if installed).
    Supported: Llama, SmolLM2, Mistral, Qwen2.
- **Details**: for any tensor, stats, histogram and a magnitude heatmap (2-D) or
  value-by-index plot (1-D).

## How it works

- **Caching**: Redis (`REDIS_URL`, default `redis://127.0.0.1:6379/0`; started by
  `docker compose up` and shared by the native server and the container) holds model
  headers, layer trees, tensor stats, traced graphs, comparisons and Hub searches, keyed by
  the exact model version (Hub commit / local file sizes and times), so changed models are
  never served stale. Without Redis the app falls back to an in-memory cache.
  `GET /api/cache` shows it; `POST /api/cache/clear` empties it.
- **Hugging Face models are not downloaded to browse them**: only safetensors
  headers are read (HTTP range requests); a tensor's bytes are fetched when clicked.
  Steering and tuning do download the weights (to the SSD).
- **Rust core** (`rust/model_viz_core`, PyO3 + rayon + memmap), used everywhere the
  work is streaming through weights on the CPU; numpy gives identical results without it:

  | Function | What | vs numpy |
  |---|---|---|
  | `stats_file` / `stats_bytes` | tensor stats, histogram, heatmap; local files memory-mapped, every element | ~27x |
  | `diff_files` / `diff_bytes` | change between two versions of a tensor + heatmap | ~10x |
  | `lora_merge` | W + scale·B·A for one tensor, any dtype in/out | faster, exact |
  | `blend` | linear / task arithmetic / SLERP / TIES for one tensor | 1.6–4.7x (SLERP ~equal) |
  | `quantize_q8_0` / `quantize_q4_0` | llama.cpp block formats, byte-identical to gguf's reference | 4–9x |
  | `nf4_dequant` | built-in QLoRA's 4-bit weights on CPU (Docker) | ~3x |
- **Data flow** rebuilds the model from `config.json` with PyTorch *fake tensors*
  (no weights, no memory) and traces it with `torch.export`. For JAX Gemma checkpoints
  the config is inferred from tensor shapes and names are mapped
  (`layer_3.attn.q_einsum` ↔ `model.layers.3.self_attn.q_proj`).
- **Layer types** come from, in order: the module's class in the rebuilt model,
  name patterns, then tensor shapes. The details panel shows which signal decided.
- **Custom model code** (`trust_remote_code`) only runs when the server allows it
  (`MODEL_VIZ_ALLOW_REMOTE_CODE=1`, set only by docker-compose) **and** you opt in
  for that repo in the UI. The opt-in pins the repo's current commit. The container
  runs as a non-root user with a read-only filesystem and no Linux capabilities.

## Limits

- Docker on macOS has no access to the Apple GPU: steering and tuning run on the
  CPU there (fine for ≤ 0.5B models, slow beyond). Docker's VM also caps memory
  (7.7 GB here); run natively for larger models.
- Steering and tuning need Hugging Face-format weights (not Orbax / ONNX / `.pt2`).
- Bare PyTorch state dicts have no graph: export with `torch.export.save` (`.pt2`)
  or to ONNX to get one.

## Tests

```bash
pytest                    # 32 offline tests (tiny models built on the fly, ~20 s)
pytest -m e2e             # real-browser test (Playwright + Chromium) against a running server
```

## Files

| File | Role |
|---|---|
| `core/storage.py` | points every model cache at the external SSD |
| `formats/loaders.py` | HF / safetensors / PyTorch / `.pt2` / ONNX / Orbax sources |
| `architecture/hf_arch.py` | rebuilds a model from config.json with fake tensors; torch.export trace |
| `architecture/graph_sources.py` | graphs without config.json: JAX Gemma (inferred), `.pt2`, ONNX |
| `architecture/tree.py` | module hierarchy, layer classification, config summary |
| `formats/stats.py` | tensor stats (Rust when available, numpy otherwise) |
| `interpret/steering.py` | activation steering + live weight editing (+ saved vectors / edits) |
| `interpret/analysis.py` | tokenizer view, logit lens, attention (Activations tab) |
| `core/cache.py` | Redis / in-memory cache + SSD tensor cache |
| `architecture/structure.py` | block stack, MLP neurons, final norm from structure |
| `core/downloads.py` | cancellable, resumable Hub downloads |
| `ops/model_ops.py` | streaming compare / LoRA merge / blend / GGUF export |
| `core/hardware.py` | NVIDIA / Apple / CPU detection, precision, memory-based limits |
| `training/nf4.py` | built-in 4-bit QLoRA (any device) |
| `training/tuning.py` | local managed tuning (datasets, LoRA / full / QLoRA, checkpoints) |
| `api/` | FastAPI app (`app.py`), shared handling (`deps.py`), request bodies (`schemas.py`), one router per area (`routes/`) |
| `static/` | frontend (plain JS): `app.js`, `dataflow.js`, `activations.js`, `steering.js`, `tuning.js`, `compare.js`, `merge.js`, `filebrowser.js` |
| `../tests/` | pytest suite (`conftest.py` builds the tiny offline models) and the Playwright test |
| `../rust/model_viz_core/` | Rust extension (PyO3 + rayon + memmap) |
| `../Dockerfile`, `../docker-compose.yml` | image build (Rust stage + runtime) and hardened run config |
