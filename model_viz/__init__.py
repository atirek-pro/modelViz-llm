"""modelViz-llm: open any model and see, steer, edit, tune, compare and export it from the browser.

Packages
  api/           FastAPI app, request handling, routers (one per area)
  core/          storage locations, hardware detection, caching, downloads
  formats/       reading checkpoints (HF, safetensors, PyTorch, .pt2, ONNX, GGUF, Orbax) and tensor statistics
  architecture/  rebuilding / tracing models, block structure, the layer tree
  interpret/     activation steering, weight editing, activations analysis
  training/      fine-tuning jobs and the built-in 4-bit QLoRA
  ops/           compare, LoRA merge, blend, GGUF export
  lab.py         the Python API (Model) for notebooks and scripts

Python API:  from model_viz import Model   (see model_viz/lab.py)

Storage (the external SSD) is configured by model_viz.api.deps before any model library is imported;
scripts can call model_viz.core.storage.configure_storage() themselves.
"""


def __getattr__(name):           # lazy, so `python -m model_viz` doesn't import the notebook API
    if name in ("Model", "plot_grid", "Experiment"):
        from model_viz import lab
        return getattr(lab, name)
    raise AttributeError(name)
