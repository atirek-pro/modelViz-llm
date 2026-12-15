<div align="center">

# modelViz-llm

**Open any neural network and see everything inside it: from the module graph and the traced data flow down to individual weight values. Then steer it, edit it, fine-tune it, compare it, merge it and export it, all from your browser.**

[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](#requirements)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](#requirements)
[![Rust core](https://img.shields.io/badge/core-Rust%20%2B%20PyO3-orange)](#rust-core)
[![Docker](https://img.shields.io/badge/docker-ready-2496ed)](#run-with-docker)
[![Tests](https://img.shields.io/badge/tests-66%20passing-brightgreen)](#testing)

</div>

<p align="center">
  <img src="docs/images/overview.png" alt="modelViz-llm: module graph, summary tiles and details of SmolLM2-135M" width="100%">
</p>

---

## Showcase

<table>
<tr>
<td width="50%" valign="top">
<b>Traced data flow</b><br>
<sub>The real computation graph from <code>torch.export</code> on a weightless copy: every projection, norm and residual</sub><br><br>
<img src="docs/images/dataflow.png" alt="Data flow graph">
</td>
<td width="50%" valign="top">
<b>31B-parameter model, without downloading it</b><br>
<sub>Gemma 4 31B (vision + text) read from file headers alone: 58 GB of weights, a few MB transferred</sub><br><br>
<img src="docs/images/gemma4-flow.png" alt="Gemma 4 vision encoder data flow">
</td>
</tr>
<tr>
<td valign="top">
<b>Activation patching</b><br>
<sub>Which layers and tokens carry the fact "Eiffel Tower → Paris": attention vs MLP output, layer × token</sub><br><br>
<img src="docs/images/patching.png" alt="Activation patching heatmap">
</td>
<td valign="top">
<b>Logit lens</b><br>
<sub>What every layer would predict next, with confidence</sub><br><br>
<img src="docs/images/logit-lens.png" alt="Logit lens">
</td>
</tr>
<tr>
<td valign="top">
<b>Activation steering</b><br>
<sub>A steering vector added at one layer, original vs modified output side by side</sub><br><br>
<img src="docs/images/steering.png" alt="Steering: original vs steered output">
<img src="docs/images/steering-layers.png" alt="Steering vector strength per layer">
</td>
<td valign="top">
<b>Every tensor, down to its values</b><br>
<sub>Shape, dtype, statistics computed in Rust, and how its layer type was detected from the computation</sub><br><br>
<img src="docs/images/details.png" alt="Tensor details" width="70%">
</td>
</tr>
<tr>
<td valign="top">
<b>Parameters per block</b><br>
<sub>Each block split by component type, detected from what it computes</sub><br><br>
<img src="docs/images/parameters.png" alt="Parameters per block">
</td>
<td valign="top">
<b>Light and dark</b><br>
<sub>GPT-2 in the dark theme, with unused checkpoint tensors flagged</sub><br><br>
<img src="docs/images/dark.png" alt="Dark theme">
</td>
</tr>
</table>

<p align="center"><img src="docs/images/gemma4-tiles.png" alt="Gemma 4 31B summary tiles" width="100%"></p>

---

## Contents

- [Showcase](#showcase)
- [Why modelViz-llm](#why-modelviz-llm)
- [Features](#features)
- [Supported model sources](#supported-model-sources)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Using the app](#using-the-app)
- [Architecture](#architecture)
- [HTTP API](#http-api)
- [Security model](#security-model)
- [Performance](#performance)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)
- [Project layout](#project-layout)
- [JAX / Gemma 3 QLoRA script](#jax--gemma-3-qlora-script)
- [Contributing](#contributing)
- [License](#license)

---

## Why modelViz-llm

Tools like Netron show a model's static graph. modelViz-llm goes further. It reads the **real
architecture** of any model (nothing is hard-coded per model), shows **real weights**
without downloading the whole model, and lets you **change the model and watch the effect**:

- **Inspect.** You get the module tree, the traced computation graph, parameter breakdowns, and per-tensor statistics, histograms and heatmaps.
- **Understand.** You can see the tokenizer, the logit lens at every layer, attention maps and MLP neuron activations.
- **Intervene.** You can apply activation steering (contrastive activation addition) and live, undoable weight edits.
- **Train.** You can run SFT, distillation and DPO with LoRA, QLoRA or full fine-tuning, with evaluation and checkpoints.
- **Ship.** You can diff models, merge LoRA adapters, blend models (linear / task arithmetic / SLERP / TIES), and export to GGUF.

## Features

| Area | What you get |
|---|---|
| **Modules** | Full module hierarchy; repeated blocks are collapsed; weightless modules (activations, rotary, pooling) are shown too |
| **Data flow** | Computation graph traced with `torch.export` on a *weightless* (fake-tensor) model. Shows residuals, attention matmul/softmax, RoPE, activations and vision towers. A templated layout means "Expand all" works on any size. Nodes and whole blocks can be dragged; edges and group outlines follow; positions are remembered per model; "Reset layout" undoes it |
| **Parameters** | Parameters by component type, per-block breakdown, and every tensor with shape, dtype and size. Tied weights are flagged |
| **Details** | For any tensor: statistics, histogram, 2-D magnitude heatmap or 1-D value plot. Remote tensors get an instant 8 MB preview, then "Load all rows" |
| **Activations** | Tokenizer view, logit lens per layer, the final answer's rank and probability at each layer, attention maps per head, MLP neuron heatmaps, and one-click neuron ablation |
| **Steering** | Steering vectors computed from positive/negative examples, applied to one or many layers. Original and steered output are generated side by side. Vectors can be saved and loaded |
| **Weight editing** | The same edits for every parameter of every model. Whole tensor: scale, add, fill, zero, noise, clamp. Slices along any dimension: scale, zero, fill, noise, copy, swap. Single element: set. Slices can be indexed by number, by attention-head block, or by **word** on vocabulary-sized dimensions. Edits are live, can be toggled, persist across sessions, and the edited model can be saved |
| **Tuning** | A local take on Google's [open-model tuning](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/open-model-tuning). Tasks: SFT, distillation (sequence or logit KD) and DPO. Modes: LoRA, QLoRA and full. Also: validation, perplexity before → after, resume from a checkpoint, and a merged `final/` model |
| **Tuning extras** | Explore a dataset with SQL (DuckDB) before training: summary, duplicates, empty answers, over-length examples, any query (read-only, only that dataset visible). Advanced settings: LR schedule, weight decay, clipping, max steps, gradient checkpointing, loss on prompt tokens, NEFTune, rsLoRA, DoRA, extra trained modules. Optimizers (AdamW, Adafactor, SGD, 8-bit AdamW on NVIDIA), packing of short examples, evaluation every N steps, early stopping with best-adapter restore, QLoRA NF4/FP4 + double quantisation on NVIDIA. Archive or delete finished jobs (frees their disk space) |
| **Compare** | Tensor-by-tensor diff of two models, with change per layer, the most-changed tensors, and heatmaps of where inside a matrix the change happened |
| **Activation patching** | Which layers, attention-vs-MLP sub-layers and heads cause an answer: clean vs corrupted prompt, or causal tracing with noise on a subject. Diverging heatmaps plus the strongest effects |
| **Expert routing (MoE)** | Which experts each token is sent to, per layer; expert load; switch an expert off and re-run |
| **Experiments** | Save the setup (model pinned to its commit, steering, edits, analysis, patching) with a results snapshot; load, download, import, or copy as Python |
| **Python API** | `from model_viz import Model`: the same engine in notebooks (`analyze`, `patch`, `steering_vector`, `generate`, `edit`, `tensor`, `compare`) and `Experiment.load(...).run()` |
| **Merge & export** | Streaming LoRA merge; blending (linear, task arithmetic, SLERP, TIES); GGUF export with llama.cpp's own converter (any architecture llama.cpp supports; Q8_0 / F16 / BF16, plus Q4_0 and K-quants through `llama-quantize`; get the converter with `make llama-cpp`); a test run in llama.cpp from the UI |

## Supported model sources

Search the Hugging Face Hub as you type, browse your disks with **Open from disk…**, or paste a repo id or path.

| Source | Weights | Data flow | Steering / editing / tuning |
|---|:-:|:-:|:-:|
| Hugging Face repo (safetensors) | ✅ header-only, no download | ✅ traced | ✅ |
| Local folder (safetensors + `config.json`) | ✅ | ✅ traced | ✅ |
| Sentence-transformers / embedding models | ✅ incl. Pooling / Dense / Normalize stages | ✅ | — |
| PyTorch `.bin` / `.pt` / `.pth` | ✅ | — no model code | — |
| `torch.export` `.pt2` | ✅ | ✅ read from the file | — |
| ONNX | ✅ | ✅ read from the file | — |
| GGUF (local or on the Hub; all quantisations) | ✅ dequantised, header-only over the network | ✅ via transformers' GGUF mapping, or the model it was converted from | — |
| Orbax (JAX / Flax checkpoints) | ✅ | ✅ choose the model's architecture ("use this architecture") | — |
| timm (PyTorch Image Models) | ✅ | ✅ rebuilt with timm | — |
| CTranslate2 (faster-whisper, …) | ✅ incl. int8 decode | ✅ from the original model named in the repo | — |
| Core ML (WhisperKit, …) | ✅ fp16 weights | ✅ the compiled program itself; variants via `repo/variant` | — |
| Any weights-only checkpoint (bare `.pt`, GGUF without origin) | ✅ | ✅ "use this architecture": another model's config | — |
| Repos with custom code (`auto_map`) | ✅ | ✅ after opt-in (Docker only) | ✅ after opt-in |

Gated models (Gemma, Llama): accept the license on huggingface.co, then run `huggingface-cli login` (native) or set `HF_TOKEN` (Docker).

---

## Quick start

### Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | macOS 13+, Linux, or Windows (WSL2) | macOS on Apple Silicon, or Linux with an NVIDIA GPU |
| Python | 3.11 | 3.12 |
| Memory | 8 GB (browsing any size of model) | 16 GB+ (steering and tuning; limits scale with RAM/VRAM) |
| Optional | — | Rust toolchain (fast core), Redis (shared cache), llama.cpp (GGUF K-quants and test runs) |

Browsing a model only reads tensor headers, so **models of any size can be viewed** on a laptop.
Steering and tuning load real weights, and their size limits come from your actual GPU or RAM.

### Run natively

Running natively lets steering and tuning use the Apple Silicon GPU.

```bash
git clone https://github.com/gouravjha7/modelViz-llm.git
cd modelViz-llm
cp .env.example .env            # set MODELS_SSD (the drive for models) or MODELS_ROOT

# uv (https://docs.astral.sh/uv/): dependencies in pyproject.toml, exact versions in uv.lock
make install                   # = uv sync --extra torch --extra formats --extra cache --extra notebook --group dev

# optional: the Rust core (5-27x faster stats, diff, merge and quantisation)
make rust                      # the same + --extra rust (uv builds it with maturin; needs a Rust toolchain)

# where models, datasets and outputs go (see Configuration)
export MODELS_ROOT="$HOME/ai-models"

make native                    # = uv run model-viz → http://127.0.0.1:8000
```

### Run with Docker

Docker runs the app on the CPU, includes the Rust core and Redis, and sandboxes custom model code.

```bash
export MODELS_SSD="/path/to/a/drive"   # the folder that holds (or will hold) ai-models/
make up                                # build from the current code, start app + Redis, wait until ready
```

`make up` is `docker compose up -d --build` plus a readiness check; plain `docker compose up -d` also
builds from the current code every time (`pull_policy: build`, cached layers make it quick when nothing
changed), so the container never runs stale code. Other commands:

| Command | What it does |
|---|---|
| `make up` | build + run in the background, then wait until http://127.0.0.1:8000 answers |
| `make logs` / `make status` | follow the app's log / show container state and health |
| `make down` | stop the containers (models and caches stay on the SSD) |
| `make gpu` | build + run the NVIDIA variant (below) |
| `make native` | run without Docker (uses the Apple GPU) |
| `make test` / `make e2e` | offline tests / browser test against the running app |

### Run on Google Colab (free / Pro GPU)

Open [`notebooks/modelViz-llm_on_Colab.ipynb`](notebooks/modelViz-llm_on_Colab.ipynb) in Colab (*File → Open notebook →
GitHub*, or upload the file) and run it top to bottom. It:

1. checks the GPU, then clones the repository;
2. installs the project's dependencies from `pyproject.toml` with uv (Colab's CUDA PyTorch is kept);
3. stores models and outputs on **Google Drive** (`MyDrive/ai-models`, survives the session) or `/content`;
4. starts the app and opens it through Colab's proxy: everything, including tuning with bitsandbytes QLoRA and
   8-bit AdamW, runs on the Colab GPU;
5. shows the Python API on the same GPU.

From any notebook: `from model_viz import colab; colab.setup(); server = colab.launch()`.

**Use the Colab GPU from the modelViz-llm page on your own computer:** start it in Colab with
`colab.launch(window="none", tunnel=True)`. It prints a temporary HTTPS address (Cloudflare quick tunnel) and a
random access token. In your local modelViz-llm, click the **GPU chip** in the header → *Connect to a remote GPU* →
paste both (or open the printed `?remote=…&token=…` link). Everything then runs on the Colab GPU; *Use this
computer* switches back. With a token set, the server refuses requests without it and only accepts calls from pages
on `localhost`.

### Run on an NVIDIA GPU

This needs Linux or WSL2 with the NVIDIA Container Toolkit:

```bash
make gpu        # = docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

On CUDA, QLoRA uses bitsandbytes. Everywhere else it uses the built-in NF4 implementation.

> **Note:** On macOS, Docker runs inside a Linux VM with no access to the Apple GPU. Run natively for anything beyond small models.

---

## Configuration

All settings are environment variables. None of them is required if you use the defaults.

| Variable | Default | Purpose |
|---|---|---|
| `MODELS_ROOT` | `$MODELS_SSD/ai-models` | Root for every download, dataset, checkpoint, export and cache |
| `MODELS_SSD` | `/Volumes/ExternalSSD` (set yours in `.env`) | External drive that holds `ai-models/`. If neither variable resolves to an existing drive, the app refuses to start rather than filling the internal disk |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | Shared cache. Falls back to an in-memory cache if Redis is unreachable |
| `MODEL_VIZ_CACHE` | `on` | Set to `off` to disable result caching |
| `MODEL_VIZ_TENSOR_CACHE_GB` | `20` | Disk cache size for tensor bytes fetched from the Hub (LRU) |
| `MODEL_VIZ_PREVIEW_MB` | `8` | Quick-preview size for remote tensors |
| `MODEL_VIZ_MAX_TENSOR_MB` | `128` | Largest tensor read in full for the Details view |
| `MODEL_VIZ_HTTP_TIMEOUT` | — | Timeout (seconds) for Hugging Face range requests |
| `MODEL_VIZ_ALLOW_REMOTE_CODE` | unset | `1` allows per-repo opt-in to `trust_remote_code`. Set only by docker-compose |
| `HF_TOKEN` | — | Token for gated Hugging Face models |

Command-line flags: `python -m model_viz [--port 8000] [--host 127.0.0.1] [--reload]`.

### Storage layout

Everything the app writes lives under `MODELS_ROOT`:

```
ai-models/
├── huggingface/        Hugging Face downloads (HF_HOME)
├── kagglehub/          Kaggle downloads
├── torch/              PyTorch hub
├── datasets/           uploaded tuning datasets
├── tuning/<job>/       job.json, checkpoints/checkpoint-N/, checkpoints/final/
├── merged/ edited/ gguf/
├── steering/           saved steering vectors and the last session's weight edits
├── cache/tensors/      tensor bytes fetched from the Hub (LRU)
└── redis/              Redis persistence (Docker)
```

---

## Using the app

1. **Open a model.** Type a Hub id (e.g. `HuggingFaceTB/SmolLM2-135M-Instruct`), pick a suggestion, or use **Open from disk…**.
2. **Browse.** Use the **Modules**, **Data flow** and **Parameters** tabs. Click any tensor to see its **Details**.
3. **Look inside a forward pass.** In **Activations**, enter a prompt and press **Analyze**.
4. **Steer.** In **Steering**, load the weights, give examples for and against a concept, compute a vector, pick layer(s) and a strength, then generate original vs steered output.
5. **Edit weights.** In **Steering → Edit weights**, pick any parameter (or a whole module). The form shows what each dimension means, for example:
   - `model.embed_tokens.weight` → slice copy along dim 0 from `dog` onto `cat`
   - `…q_proj.weight` → slice scale, `h2`, × 0.5
6. **Fine-tune.** In **Tuning**, upload or choose a JSONL dataset (`prompt`/`completion`, chat `messages`, Vertex `contents`, or `prompt`/`chosen`/`rejected` for DPO). Then choose the task and mode and start; loss, evaluation and checkpoints stream live.
7. **Compare, merge, export.** Diff base vs tuned, merge adapters, blend models, export to GGUF and test it with llama.cpp.

---

## Architecture

### System overview

```mermaid
flowchart LR
    subgraph Client["Browser · plain ES modules, no build step"]
        UI["Modules · Data flow · Parameters<br/>Activations · Steering · Tuning<br/>Compare · Merge & export"]
        Remote["remote.js<br/>(optional remote GPU)"]
    end

    subgraph Server["FastAPI · model_viz/api"]
        Routes["routes/<br/>models · analysis · steering<br/>tuning · ops · experiments · system"]
        Auth["token middleware<br/>(MODEL_VIZ_TOKEN)"]
    end

    subgraph Engine["Engine · model_viz/core/registry.py"]
        direction TB
        Formats["formats/<br/>loaders · converted · stats"]
        Arch["architecture/<br/>hf_arch · structure · tree · graph_sources"]
        Interp["interpret/<br/>steering · analysis · patching · experiments"]
        Train["training/<br/>tuning · nf4 · dataset_sql"]
        Ops["ops/<br/>diff · LoRA merge · blend · GGUF"]
    end

    subgraph Native["Native"]
        Rust["Rust core · PyO3 + rayon + memmap<br/>stats · diff · merge · quantise · NF4"]
        Torch["PyTorch · transformers · peft<br/>timm · bitsandbytes"]
    end

    subgraph Storage["Storage"]
        Hub[("Hugging Face Hub<br/>HTTP range reads")]
        Disk[("MODELS_ROOT<br/>models · datasets · jobs")]
        Cache[("Redis or in-memory<br/>result cache")]
    end

    UI -- "JSON / HTTP" --> Routes
    Remote -. "HTTPS + token" .-> Auth --> Routes
    Routes --> Engine
    Formats --> Rust
    Ops --> Rust
    Train --> Torch
    Interp --> Torch
    Arch --> Torch
    Formats --> Hub
    Formats --> Disk
    Engine --> Cache
```

### Codebase map

```mermaid
flowchart TB
    api["api/<br/>app.py · deps.py · schemas.py · routes/*"] --> registry["core/registry.py<br/>open_model · arch_for · model_graph · tensor_stats"]

    registry --> formats
    registry --> architecture
    api --> interpret
    api --> training
    api --> ops

    subgraph formats["formats/ · read any checkpoint"]
        loaders["loaders.py<br/>HF Hub · safetensors · PyTorch · .pt2<br/>ONNX · GGUF · Orbax"]
        converted["converted.py<br/>CTranslate2 · Core ML (MIL + blobs)"]
        stats["stats.py<br/>statistics · histograms · MXFP4"]
    end

    subgraph architecture["architecture/ · structure from computation"]
        hf_arch["hf_arch.py<br/>weightless model · torch.export · analyze_ops"]
        structure["structure.py<br/>blocks · MLP out · final norm"]
        tree["tree.py<br/>module tree · quantisation · summary"]
        graph_sources["graph_sources.py<br/>.pt2 · ONNX · Core ML graphs"]
    end

    subgraph interpret["interpret/ · look inside and intervene"]
        analysis["analysis.py<br/>logit lens · attention · neurons · MoE routing"]
        patching["patching.py<br/>activation patching · causal tracing"]
        steering["steering.py<br/>steering vectors · generic weight edits"]
        experiments["experiments.py<br/>save · apply · to_python"]
    end

    subgraph training["training/ · fine-tune"]
        tuning["tuning.py<br/>SFT · distillation · DPO<br/>LoRA · QLoRA · full"]
        nf4["nf4.py<br/>built-in 4-bit QLoRA"]
        dataset_sql["dataset_sql.py<br/>DuckDB explorer"]
    end

    subgraph ops["ops/ · ship"]
        model_ops["model_ops.py<br/>diff · merge · blend · GGUF export"]
    end

    subgraph core["core/ · shared services"]
        storage["storage.py"] --- hardware["hardware.py"] --- cache["cache.py"] --- downloads["downloads.py"]
    end

    lab["lab.py · Python API<br/>Model · Experiment · plot_grid"] --> registry
    lab --> interpret
    colab["colab.py<br/>setup · launch · tunnel"] --> api
```

### What happens when you open a model

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant B as Browser
    participant A as FastAPI
    participant L as formats/loaders
    participant H as Hugging Face Hub
    participant X as architecture/hf_arch
    participant C as Cache

    U->>B: enter "google/gemma-4-31B"
    B->>A: GET /api/model?source=…
    A->>C: lookup (key = commit sha + code version)
    alt cached
        C-->>A: tree + summary
    else first open
        A->>L: open_source()
        L->>H: config.json + safetensors headers (HTTP range reads)
        H-->>L: tensor names · shapes · dtypes (a few MB, not 58 GB)
        A->>X: build weightless model (FakeTensorMode)
        X->>X: torch.export trace → analyze_ops → layer types
        X-->>A: module tree in execution order
        A->>C: store
    end
    A-->>B: tree · summary tiles · parameter breakdown
    U->>B: click a tensor
    B->>A: GET /api/tensor
    A->>L: range-read just that tensor
    L-->>A: bytes → Rust stats / histogram / heatmap
    A-->>B: details panel
```

### Flowchart: opening any model

How a path or Hub id becomes a browsable model, and where its architecture (data flow) comes from:

```mermaid
flowchart TD
    Start(["Path or Hub id"]) --> Local{"Exists on disk?"}

    Local -- yes --> Kind{"What is it?"}
    Kind -- "Orbax folder" --> Orbax["Orbax / JAX checkpoint"]
    Kind -- ".pt2" --> Pt2["torch.export program"]
    Kind -- ".onnx" --> Onnx["ONNX model"]
    Kind -- ".gguf" --> Gguf["GGUF file"]
    Kind -- "folder" --> Conv{"CTranslate2 or<br/>Core ML inside?"}
    Conv -- yes --> Converted["Converted model<br/>(CT2 / Core ML)"]
    Conv -- no --> Files{"Weight files?"}
    Files -- ".safetensors" --> St["Local safetensors"]
    Files -- ".bin / .pt / .pth" --> Pt["PyTorch checkpoint"]
    Files -- none --> Err1["Clear error:<br/>no weights found"]

    Local -- no --> Hub["Hugging Face repo<br/>org/name[/variant][@rev]"]
    Hub --> HasSt{"safetensors<br/>in the repo?"}
    HasSt -- yes --> HubSt["Header-only range reads<br/>(no full download)"]
    HasSt -- no --> Fallback{"Fallback by content"}
    Fallback --> HubAlt["Core ML · CTranslate2 ·<br/>GGUF header · config.json only"]
    Hub -. "401 / 403 / 404" .-> Err2["Gated or private:<br/>how to log in"]

    Orbax & Pt2 & Onnx & Gguf & Converted & St & Pt & HubSt & HubAlt --> ArchQ{"How to get the<br/>data flow?"}
    ArchQ -- "Core ML" --> MIL["Graph from the MIL program"]
    ArchQ -- ".pt2" --> EP["The exported graph itself"]
    ArchQ -- "ONNX, no config" --> OnnxG["ONNX graph"]
    ArchQ -- "user chose another<br/>model's architecture" --> Chosen["That model's config.json"]
    ArchQ -- "config.json<br/>(or GGUF / CT2 origin)" --> Trace["Weightless model<br/>(FakeTensorMode) →<br/>torch.export trace"]
    Chosen --> Trace
    ArchQ -- "nothing" --> Tree["Module tree from<br/>tensor names only"]

    classDef src fill:#e8f0fe,stroke:#2f6fdf,color:#1f2328
    classDef ok fill:#e6f6ef,stroke:#1aa37a,color:#1f2328
    classDef err fill:#fdecea,stroke:#d1453b,color:#1f2328
    class Orbax,Pt2,Onnx,Gguf,Converted,St,Pt,HubSt,HubAlt src
    class MIL,EP,OnnxG,Trace,Tree ok
    class Err1,Err2 err
```

### Flowchart: deciding a layer's type

No names or per-model rules: each module's type comes from **what it computes** in the traced forward pass (`analyze_ops` in `architecture/hf_arch.py`). Every module is checked in this order:

```mermaid
flowchart TD
    M(["Module in the traced graph"]) --> E{"Runs an index lookup?"}
    E -- "yes, inside attention" --> AttnPB["Attention<br/>(position-bias lookup)"]
    E -- yes --> Emb["Embedding"]
    E -- no --> N{"Normalises?<br/>norm op, or mean → rsqrt / sqrt / pow"}
    N -- yes --> Norm["Norm"]
    N -- no --> Act{"Leaf applying a nonlinearity,<br/>not part of attention / MLP?"}
    Act -- yes --> Activ["Activation"]
    Act -- no --> A{"Inside a module that runs<br/>softmax(q·kᵀ) or fused attention?"}
    A -- yes --> Attn["Attention"]
    A -- no --> S{"Inside a module running a causal<br/>conv + exp / cumsum (selective scan)?"}
    S -- yes --> SSM["SSM"]
    S -- no --> C{"Convolution inside a block?"}
    C -- yes --> Other["Other"]
    C -- no --> F{"Inside the module that<br/>applies the nonlinearity?"}
    F -- yes --> MLP["MLP / FFN"]
    F -- no --> R{"Its residual sub-layer<br/>holds exactly one core?"}
    R -- yes --> Sub["That core's type<br/>(e.g. BERT SelfOutput → attention)"]
    R -- no --> Pos{"Where does it run?"}
    Pos -- "after the last block" --> Head["Head"]
    Pos -- "entirely before the first block" --> Emb2["Embedding stage"]
    Pos -- "container" --> Cont["The one type all its<br/>children share"]

    classDef t fill:#e6f6ef,stroke:#1aa37a,color:#1f2328
    class AttnPB,Emb,Norm,Activ,Attn,SSM,Other,MLP,Sub,Head,Emb2,Cont t
```

When a model can't be traced at all, module classes, then names, then shapes are used as fallbacks, and the details panel says which rule decided ("Type detected by").

### Swimlane: a fine-tuning job

Who does what, from uploading data to a merged model. The steps are numbered in order, and dashed arrows repeat until the job is done.

<p align="center"><img src="docs/images/swimlane-tuning.svg" alt="Swimlane: fine-tuning job across You, Browser, FastAPI, Tuning worker, GPU and Storage" width="100%"></p>

### Swimlane: using a Colab GPU from your own page

<p align="center"><img src="docs/images/swimlane-colab.svg" alt="Swimlane: connecting the local modelViz-llm page to a Colab GPU through a Cloudflare tunnel" width="100%"></p>

<sub>The swimlanes are generated by <code>docs/diagrams/swimlanes.py</code> (edit the steps there, then run <code>python docs/diagrams/swimlanes.py</code>).</sub>

### Where it runs

```mermaid
flowchart LR
    subgraph Laptop["Your computer"]
        Page["modelViz-llm page<br/>127.0.0.1:8000"]
        Native["make native<br/>uv run model-viz<br/>(Apple GPU · MPS)"]
        Docker["make up<br/>Docker · CPU"]
    end

    subgraph GPUHost["Linux + NVIDIA"]
        DockerGPU["make gpu<br/>Docker · CUDA 12.8<br/>bitsandbytes QLoRA"]
    end

    subgraph Colab["Google Colab"]
        Nb["notebook<br/>colab.launch(tunnel=True)"]
        Tunnel["Cloudflare quick tunnel<br/>+ access token"]
        Drive[("Google Drive<br/>models · jobs")]
    end

    Page --> Native
    Page --> Docker
    Page -. "GPU chip → Connect to a remote GPU" .-> Tunnel --> Nb
    Nb --> Drive
```

Every target installs from the same `pyproject.toml` + `uv.lock`, so versions match on the laptop, in Docker, in CI and on Colab.

**Key design decisions**

- **No per-model code.** The architecture is rebuilt from the model's own `config.json` with fake tensors, so no memory is used and no weights are loaded. Layer types come from **what each module computes** in a traced forward pass: softmax over q·kᵀ is attention, the residual sub-layer holding the nonlinearity is the MLP, normalisation ops are norms, an index lookup is an embedding, and whatever runs after the last block is the head. Module classes, then names, then shapes are used only when no model can be traced. The tree lists modules in the order they run. Weight editing reads each dimension's meaning from the owning module's type.
- **Lazy, version-keyed data.** Only safetensors headers are fetched for browsing. Every cache key includes a fingerprint (the Hub commit sha, or local file size and modification time), so a changed model is never served stale data.
- **Reversible edits.** Each edited parameter is rebuilt from its original copy plus the enabled edits, so any edit can be toggled or removed exactly.
- **Streaming operations.** Diff, merge, blend and GGUF export process one tensor at a time, so model size is bounded by disk space, not RAM.

### Rust core

`rust/model_viz_core` is an optional PyO3 extension. Every function has a numpy fallback that gives identical results.

| Function | Purpose | Speed-up vs numpy |
|---|---|---|
| `stats_file` / `stats_bytes` | stats, histogram and heatmap over every element (memory-mapped) | ~27× |
| `diff_files` / `diff_bytes` | change between two versions of a tensor | ~10× |
| `lora_merge` | W + scale·B·A, any dtype | faster, exact |
| `blend` | linear / task arithmetic / SLERP / TIES | 1.6–4.7× |
| `quantize_q8_0` / `quantize_q4_0` | GGUF blocks, byte-identical to the `gguf` reference | 4–9× |
| `nf4_dequant` | built-in QLoRA dequantisation on CPU | ~3× |

---

## Python API

The same engine as the web app, for notebooks and scripts:

```python
from model_viz import Model, Experiment, plot_grid

m = Model("HuggingFaceTB/SmolLM2-135M-Instruct")       # opens without downloading the weights
m.layers(kind="attention")                             # modules by type (from the traced computation)
w = m.tensor("model.layers.0.self_attn.q_proj.weight") # numpy; only this tensor is fetched

m.load()                                               # real weights (cached, resumable download)
p = m.patch("The Eiffel Tower is located in the city of", "Paris",
            corrupted="The Colosseum is located in the city of", wrong="Rome", mode="heads")
plot_grid(p)                                           # layers x heads: share of the answer restored
v = m.steering_vector(["I love this"], ["I hate this"])
m.generate("Tell me about your day", vector=v, layers="8", strength=1.0)

Experiment.load("my-finding").run()                    # re-run an experiment saved in the app
```

## HTTP API

The UI is a thin client over a JSON API (45 endpoints). Interactive docs are served at
**`/docs`** (Swagger) and **`/redoc`**. Main groups:

| Prefix | Purpose |
|---|---|
| `/api/model`, `/api/graph`, `/api/tensor` | tree and summary, traced graph, tensor stats (`?full=true`) |
| `/api/hub/search`, `/api/fs/list`, `/api/remote_code` | Hub search, local file browser, custom-code opt-in |
| `/api/steer/*` | load, vectors, generate, `targets`, `target`, `edits`, save |
| `/api/tokenize`, `/api/analyze*` | tokenizer, logit lens, attention, neurons |
| `/api/tuning/*` | datasets, jobs, cancel, compare |
| `/api/ops/*` | diff, LoRA merge, blend, GGUF export and run, background tasks |
| `/api/cache`, `/api/cache/clear`, `/api/storage` | cache and disk status |

Example: zero the 1472nd MLP neuron of layer 15.

```bash
curl -X POST localhost:8000/api/steer/edits -H 'Content-Type: application/json' -d '{
  "source": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "tensor": "model.layers.15.mlp.down_proj.weight",
  "op": "slice_zero", "args": {"dim": 1, "index": "1472"}}'
```

---

## Security model

modelViz-llm can read local file paths and run model code, so it is **local-first by design**:

- **Localhost only.** The server binds to `127.0.0.1` by default, and Docker publishes ports on `127.0.0.1` only. Do not expose it to a network without adding authentication in front of it.
- **Custom model code is opt-in twice.** The server must allow it (`MODEL_VIZ_ALLOW_REMOTE_CODE=1`, which only docker-compose sets), and you must opt in per repository in the UI. The opt-in pins that repo's current commit.
- **The container is hardened:** non-root user, read-only root filesystem, all Linux capabilities dropped, `no-new-privileges`, and size-limited `tmpfs`. The model drive is mounted read-only for browsing.
- **No secrets in the repo.** `HF_TOKEN` is read from the environment; `.env` and local IDE/assistant settings are git-ignored.

---

## Performance

Indicative numbers on an Apple M-series laptop:

| Operation | Time |
|---|---|
| Open a Hub model (headers only, parallel fetch) | ~1–3 s; instant when cached |
| Details of a remote embedding matrix (8 MB preview) | ~2.5 s, vs ~50 s for the full tensor |
| Tensor stats, Rust vs numpy | ~27× faster |
| Repeat visits (Redis cache) | served from cache, keyed by model version |

Maximum model size for steering and tuning is computed from available memory. The planning figures, in bytes per parameter: inference 2.5, LoRA 3, full fine-tuning 18, bitsandbytes QLoRA 1.2, built-in QLoRA 2.3.

---

## Testing

```bash
uv run pytest          # 66 offline tests; tiny models are built on the fly (~20 s, no network)
pytest -m e2e          # real-browser test with Playwright + Chromium against a running server
MODEL_VIZ_NETWORK_TESTS=1 pytest -m network   # real Hub models vs. the model transformers builds
```

CI (GitHub Actions, `.github/workflows/ci.yml`) runs the offline suite on Python 3.11 and 3.12 with
the Rust core built from source on every push and pull request, and the network comparison weekly
(or on demand from the Actions tab).

The suite covers every loader format, tree building and classification, embedding models, caching, the Rust/numpy parity, the ops (diff, merge, blend, GGUF), steering, generic weight editing, and the API.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| App refuses to start: storage not found | Plug in the drive, or set `MODELS_ROOT` to an existing folder |
| "The server is older than this page" | Restart `python -m model_viz` (or `make up`) |
| A large tensor shows only a preview | Expected for Hub models; press **Load all rows** |
| Hub requests time out | Slow network: raise `MODEL_VIZ_HTTP_TIMEOUT`; results are cached once fetched |
| 401 / 403 on Gemma or Llama | Accept the license on huggingface.co, then `huggingface-cli login` or set `HF_TOKEN` |
| Steering or tuning is slow in Docker on a Mac | Docker can't use the Apple GPU; run natively |
| "uses custom code" | Use Docker and opt in for that repo in the UI |
| A cache seems stale | `curl -X POST localhost:8000/api/cache/clear` |

---

## Known limitations

- Steering, editing and tuning need Hugging Face-format weights (not Orbax, ONNX, `.pt2` or GGUF).
- Bare PyTorch state dicts have no graph. Export with `torch.export.save` (`.pt2`) or to ONNX to get one.
- GGUF export needs llama.cpp's converter (`make llama-cpp`, pinned to your installed llama.cpp build).
- Mixture-of-experts models are fully viewable, steerable and editable (fused expert tensors can be
  edited one expert at a time). The Activations neuron view covers dense MLPs and shared experts;
  routed-only experts have no single neuron list to show.
- The NVIDIA (CUDA / bitsandbytes) paths are implemented but have had limited real-hardware testing.
- Activations choose which layer's MLP neurons to display by common projection names (`down_proj`, `c_proj`, `fc2`, …). Weight editing itself uses no layer names.

---

## Project layout

```
.
├── model_viz/                 the application (Python package)
│   ├── __main__.py            python -m model_viz
│   ├── api/                   HTTP layer
│   │   ├── app.py             FastAPI app: routers + static frontend
│   │   ├── deps.py            shared state: opened models, architecture, steering model, custom-code opt-in
│   │   ├── schemas.py         request bodies
│   │   └── routes/            models · steering · analysis · tuning · ops · system
│   ├── core/                  storage · hardware · cache · downloads · registry (the engine: opened models, stats, graphs)
│   ├── formats/               loaders (every checkpoint format) · stats
│   ├── architecture/          hf_arch (rebuild + trace) · graph_sources · structure · tree
│   ├── interpret/             steering (+ weight editing) · analysis (activations, MoE routing) · patching · experiments
│   ├── training/              tuning (SFT / distill / DPO) · nf4 (QLoRA)
│   ├── ops/                   model_ops (compare · merge · blend · GGUF)
│   ├── lab.py                 Python API: Model, Experiment, plot_grid
│   ├── static/                frontend (index.html, *.js, styles.css, vendor/dagre)
│   └── README.md              in-depth feature notes
├── rust/model_viz_core/       Rust extension (PyO3 + rayon + memmap2)
├── tests/                     pytest suite + Playwright e2e test
├── Dockerfile                 multi-stage: Rust wheel → slim Python runtime
├── docker-compose.yml         app + Redis, hardened
├── docker-compose.gpu.yml     NVIDIA override
├── train_qlora.py             JAX / Tunix QLoRA for Gemma 3 4B
├── inspect_model.py           walk a Flax NNX Gemma model's modules and weights
├── pyproject.toml             dependencies + extras (torch / cuda / nvidia / formats / cache / rust / jax-train)
└── uv.lock                    exact versions (uv sync)
```

## JAX / Gemma 3 QLoRA script

`train_qlora.py` is a standalone, pure-JAX SFT + QLoRA recipe for **Gemma 3 4B**, built on
Tunix (trainer), Qwix (LoRA + NF4) and Flax NNX. It is meant for a TPU or an NVIDIA GPU, since JAX only uses the CPU on macOS.

```bash
uv sync --extra jax-train               # TPU: uv pip install "jax[tpu]" · GPU: "jax[cuda12]"
python train_qlora.py
python inspect_model.py                # print the module tree and parameter shapes
```

Checkpoints are written in Orbax format and can be opened in modelViz-llm.

---

## Contributing

1. Fork the repository and branch from `main`.
2. Keep the app free of per-model special cases. Derive behaviour from configs, module types and shapes.
3. Add or extend tests in `tests/`, run `pytest`, and run `pytest -m e2e` for UI changes.
4. If you change the Rust core, keep the numpy fallback and the parity tests in sync.
5. Open a pull request into `main` with a description of the change and how you verified it.

## License

No license has been chosen yet, so all rights are reserved by the author until one is added. If you plan to share the project, add a `LICENSE` file (for example MIT or Apache-2.0).
