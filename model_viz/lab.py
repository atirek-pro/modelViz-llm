"""Python API: the same engine as the web app, for notebooks and scripts.

    from model_viz import Model

    m = Model("HuggingFaceTB/SmolLM2-135M-Instruct")      # opens without downloading the weights
    m.summary["total_params"], m.config                  # what the model is
    m.layers(kind="attention")                            # layer paths by type (from the traced computation)
    w = m.tensor("model.layers.0.self_attn.q_proj.weight")  # numpy array (only this tensor is fetched)

    m.load()                                              # real weights (downloaded once, cancellable)
    a = m.analyze("The capital of France is")             # logit lens, neurons, MoE routing
    p = m.patch("The Eiffel Tower is in the city of", "Paris",
                corrupted="The Colosseum is in the city of", wrong="Rome", mode="heads")
    v = m.steering_vector(["I love this"], ["I hate this"])
    m.generate("Tell me about your day", vector=v, layers="6-8", strength=0.5)
    m.edit("model.layers.3.mlp", "scale", factor=0.5); m.reset_edits()

Storage: models go to MODELS_ROOT (the external SSD by default) when it exists, otherwise to the normal
Hugging Face cache. Only one model's weights are loaded at a time (shared with the web app if it runs
in the same process).
"""

from __future__ import annotations

from model_viz.core.storage import configure_storage

configure_storage(required=False)      # SSD if present; otherwise the default caches (never fail in a notebook)

import numpy as np  # noqa: E402

from model_viz.core import registry  # noqa: E402
from model_viz.core.registry import EngineError  # noqa: E402,F401


class Model:
    """One model, opened lazily: viewing needs no weights; `load()` brings in the real weights."""

    def __init__(self, source: str):
        self.source = source.strip()
        self._item = registry.open_model(self.source)

    def __repr__(self):
        s = self.summary
        return (f"Model({self.source!r}: {s.get('total_params', 0) / 1e6:,.1f}M parameters, "
                f"{s['config'].get('num_layers', '?')} layers, {s['arch'].get('name') or s['source_kind']})")

    # ------------------------------------------------------------------ viewing (no weights needed)
    @property
    def summary(self) -> dict:
        return self._item.summary

    @property
    def config(self) -> dict:
        return self._item.summary.get("config", {})

    @property
    def tree(self) -> dict:
        """Module tree: {name, path, kind, kind_by, params, children | tensor}."""
        return self._item.tree

    def layers(self, kind: str | None = None) -> list[dict]:
        """Modules (not tensors), optionally of one type: embedding / attention / mlp / norm / head / ssm / activation."""
        out = []

        def walk(n):
            if "tensor" not in n and n.get("path"):
                if kind is None or n.get("kind") == kind:
                    out.append({"path": n["path"], "kind": n.get("kind"), "cls": n.get("cls"), "params": n.get("params", 0)})
            for c in n.get("children", []):
                walk(c)
        walk(self.tree)
        return out

    def tensors(self) -> dict:
        """name -> (dtype, shape) for every stored tensor."""
        return {n: (m.dtype, tuple(m.shape)) for n, m in self._item.src.tensors.items()}

    def tensor(self, name: str, max_mb: float = 512) -> np.ndarray:
        """A tensor as a float32 numpy array. For Hub models only this tensor's bytes are downloaded.
        Tensors bigger than `max_mb` are cut to their leading rows (a warning says so)."""
        if name not in self._item.src.tensors:
            raise KeyError(f"no tensor named {name}")
        arr, sampled = self._item.src.load(name, int(max_mb * 2**20))
        if sampled:
            import warnings
            warnings.warn(f"{name} is larger than {max_mb} MB: returning its first {arr.shape[0]} rows")
        return arr

    def tensor_stats(self, name: str, full: bool = True) -> dict:
        return registry.tensor_stats(self.source, name, full)

    def graph(self) -> dict:
        """Traced data-flow graph: {nodes, edges, blocks, ...}."""
        return registry.model_graph(self.source)

    # ------------------------------------------------------------------ running (real weights)
    def load(self) -> "Model":
        """Load the real weights (downloaded once into the cache; resumable)."""
        self._sm = registry.steering_model(self.source, load=True)
        return self

    @property
    def _m(self):
        from model_viz.interpret import steering
        m = steering.loaded(self.source)
        if m is None:
            raise EngineError("call .load() first (the weights aren't loaded, or another model replaced them)", 409)
        return m

    @property
    def hf_model(self):
        """The underlying transformers model (with any active weight edits)."""
        return self._m.model

    @property
    def tokenizer(self):
        return self._m.tok

    def analyze(self, prompt: str, chat: bool = False) -> dict:
        """One forward pass read at every layer: logit lens (`layers`), MLP neurons, MoE `routing`, attention ids."""
        from model_viz.interpret import analysis
        return analysis.analyze(self._m, prompt, chat)

    def attention(self, analysis_result: dict, layer: int) -> np.ndarray:
        """Attention weights [heads, tokens, tokens] of one layer from an `analyze()` result."""
        from model_viz.interpret import analysis
        return np.array(analysis.attention(analysis_result["id"], layer)["weights"], dtype=np.float32)

    def routing(self, analysis_result: dict, layer: int) -> np.ndarray:
        """MoE router probabilities [tokens, experts] of one layer from an `analyze()` result."""
        from model_viz.interpret import analysis
        return np.array(analysis.routing(analysis_result["id"], layer)["probs"], dtype=np.float32)

    def patch(self, clean: str, answer: str, corrupted: str | None = None, wrong: str | None = None,
              subject: str | None = None, mode: str = "residual", chat: bool = False, noise: float = 3.0) -> dict:
        """Activation patching / causal tracing. `grids` hold numpy arrays [layers, tokens or heads]:
        the share of the clean answer each patched piece restores."""
        from model_viz.interpret import patching
        r = patching.run(self._m, clean, answer, corrupted, wrong, subject, mode, chat, noise)
        r["grids"] = {k: np.array(v, dtype=np.float32) for k, v in r["grids"].items()}
        return r

    # steering + edits
    def steering_vector(self, positive: list[str], negative: list[str]) -> dict:
        """Contrastive activation-addition vector: per-layer difference of mean activations."""
        v = self._m.compute_vector(list(positive), list(negative))
        v["positive"], v["negative"] = list(positive), list(negative)
        return v

    def generate(self, prompt: str, vector: dict | None = None, layers="auto", strength: float = 1.0,
                 max_new_tokens: int = 60, chat: bool = True) -> dict:
        """{"baseline": original model, "steered": with the vector and / or weight edits}."""
        if layers == "auto":
            layers = vector.get("suggested_layer", 0) if vector else 0
        return self._m.generate(prompt, vector["id"] if vector else None, layers, strength, max_new_tokens, chat)

    def edit(self, target: str, op: str, **args) -> dict:
        """Change weights live (undoable): op in scale / add / fill / zero / noise / clamp / slice_scale /
        slice_zero / slice_fill / slice_noise / slice_copy / slice_swap / element. See `edit_target()`."""
        return self._m.add_edit(target, op, {k: (str(v) if k in ("index", "source", "a", "b", "position") else v)
                                             for k, v in args.items()})

    def edit_target(self, target: str) -> dict:
        """What a parameter's dimensions mean (and how they can be indexed: numbers, h0-3, words)."""
        return self._m.target_info(target)

    @property
    def edits(self) -> list[dict]:
        return self._m.edits

    def reset_edits(self):
        self._m.reset_edits()

    def save_edited(self, name: str) -> str:
        """Save the model with the active edits as a loadable folder; returns its path."""
        return self._m.save_edited(name)

    # whole-model operations
    def compare(self, other: "Model | str") -> dict:
        """Tensor-by-tensor change between this model and another version of it."""
        from model_viz.ops import model_ops
        return model_ops.diff_models(self.source, other.source if isinstance(other, Model) else other)


class Experiment(dict):
    """A saved / shared experiment (see interpret/experiments.py for the format).

        e = Experiment.load("eiffel-heads")          # by name (MODELS_ROOT/experiments) or a .json path
        m = e.apply()                                # model loaded, edits re-applied, ready to run
        results = e.run()                            # re-runs its steering / analysis / patching
        print(e.to_python())                         # the same thing as a script
    """

    @classmethod
    def load(cls, name_or_path: str) -> "Experiment":
        import json
        from pathlib import Path

        from model_viz.interpret import experiments
        p = Path(name_or_path).expanduser()
        data = json.loads(p.read_text()) if p.suffix == ".json" and p.exists() else experiments.get(name_or_path)
        return cls(experiments.validate(data))

    @classmethod
    def new(cls, model: "Model | str", name: str, note: str = "", **parts) -> "Experiment":
        from model_viz.interpret import experiments
        src = model.source if isinstance(model, Model) else model
        return cls(experiments.new(src, name, note, **parts))

    def apply(self) -> Model:
        from model_viz.interpret import experiments
        info = experiments.apply(dict(self))
        if not info["commit_matches"]:
            import warnings
            warnings.warn(f"the model changed since this experiment was saved (now at {info['commit']})")
        m = Model(self["model"]["source"])
        m._vector = info["vector"]
        return m

    def run(self) -> dict:
        m = self.apply()
        out = {}
        st = self.get("steering")
        if st and st.get("prompt"):
            out["steering"] = m.generate(st["prompt"], vector=m._vector, layers=str(st.get("layers", "auto")),
                                         strength=st.get("strength", 1.0), max_new_tokens=st.get("max_new_tokens", 60),
                                         chat=st.get("chat", True))
        an = self.get("analysis")
        if an and an.get("prompt"):
            out["analysis"] = m.analyze(an["prompt"], an.get("chat", False))
        pt = self.get("patching")
        if pt and pt.get("clean"):
            out["patching"] = m.patch(pt["clean"], pt.get("answer", ""), pt.get("corrupted") or None, pt.get("wrong") or None,
                                      pt.get("subject") or None, pt.get("mode", "residual"))
        return out

    def save(self, name: str | None = None, capture: bool = True) -> str:
        from model_viz.interpret import experiments
        if name:
            self["name"] = name
        data = experiments.capture(dict(self)) if capture else dict(self)
        self.update(data)
        return experiments.save(data)["path"]

    def to_python(self) -> str:
        from model_viz.interpret import experiments
        return experiments.to_python(dict(self))


def plot_grid(result: dict, which: str | None = None, ax=None):
    """Matplotlib heatmap of a `patch()` result (needs matplotlib)."""
    import matplotlib.pyplot as plt
    name = which or next(iter(result["grids"]))
    g = result["grids"][name]
    ax = ax or plt.subplots(figsize=(min(14, 2 + g.shape[0] * 0.35), 1 + g.shape[1] * 0.3))[1]
    lim = max(1e-6, float(np.abs(g).max()))
    im = ax.imshow(g.T, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xlabel("layer")
    ax.set_yticks(range(g.shape[1]))
    ax.set_yticklabels([f"head {i}" for i in range(g.shape[1])] if name == "heads" else result["tokens"])
    ax.set_title(f"{name}: share of the clean answer restored")
    plt.colorbar(im, ax=ax)
    return ax
