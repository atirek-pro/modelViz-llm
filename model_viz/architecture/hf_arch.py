"""Rebuild a Hugging Face model from its config.json using *fake* tensors
(no weights, no memory), so we can:

  1. learn the Python class of every module (LlamaRMSNorm, Qwen2Attention, ...)
     -> reliable layer classification for any architecture transformers knows;
  2. trace the real data-flow graph with torch.export
     -> residual connections, attention math, activations, in execution order.

Architectures built into `transformers` work out of the box. Models that ship
their own modelling code (config.json has "auto_map") are only rebuilt when the
user explicitly opted in for that repo, pinned to a commit, and the server was
started with MODEL_VIZ_ALLOW_REMOTE_CODE=1 (the Docker setup does this, so the
code runs inside the container).
"""

from __future__ import annotations

import operator
import re
import threading
from collections import Counter

# Ops that only move/reshape/cast data: hidden from the graph, edges pass through them.
_PASSTHROUGH = {
    "_assert_tensor_metadata", "_assert_scalar", "to", "_to_copy", "transpose", "t", "permute",
    "unsqueeze", "squeeze", "slice", "select", "view", "_unsafe_view", "reshape", "expand",
    "expand_as", "contiguous", "dropout", "alias", "detach", "detach_", "lift_fresh_copy",
    "clone", "flatten", "unflatten", "type_as", "getitem", "split", "split_with_sizes", "chunk",
    "unbind", "repeat", "repeat_interleave", "as_strided", "copy", "copy_", "sym_size",
}
# Ops whose output depends only on shapes/dtypes, not on values: they start new
# (non-activation) chains such as the causal mask, so lineage doesn't flow through them.
_SHAPE_SOURCES = {
    "new_ones", "new_zeros", "new_full", "new_empty", "zeros_like", "ones_like", "full_like",
    "empty_like", "arange", "zeros", "ones", "full", "empty", "scalar_tensor",
}

_CLASS_KIND_RULES = [
    (re.compile(r"Rotary|Positional", re.I), None),
    # BERT-family blocks: XSelfOutput = attention's output projection, XIntermediate / XOutput = the MLP
    (re.compile(r"SelfOutput|AttnOutput|AttentionOutput", re.I), "attention"),
    (re.compile(r"Intermediate|(?<!Self)Output$", re.I), "mlp"),
    (re.compile(r"Pooling|Pooler", re.I), "head"),
    (re.compile(r"Norm", re.I), "norm"),
    (re.compile(r"Embed", re.I), "embedding"),
    (re.compile(r"Mamba|Mixer|SSM|Rwkv|S4D?\b|Hyena", re.I), "ssm"),     # state-space / recurrent mixers
    (re.compile(r"Activation|GELU|SiLU|ReLU|Tanh|Sigmoid|Softmax|Mish|Swish|GLU\b", re.I), "activation"),
    (re.compile(r"Attention|Attn", re.I), "attention"),
    (re.compile(r"MLP|FeedForward|FFN|Expert|MoE|Mlp|Router", re.I), "mlp"),
    (re.compile(r"LMHead|Head$", re.I), "head"),
]


def _checkpoint_renames(model) -> list:
    """(regex, replacement) pairs that transformers itself applies to checkpoint keys when loading
    (e.g. ViT 'encoder.layer.' -> 'layers.', legacy LayerNorm 'gamma' -> 'weight'). Only plain renames:
    converters that merge / split tensors can't map one name to one name."""
    try:
        from transformers.conversion_mapping import WeightRenaming, get_model_conversion_mapping
        out = []
        for t in get_model_conversion_mapping(model):
            if type(t) is not WeightRenaming:
                continue
            for src, tgt in zip(t.source_patterns, t.target_patterns):
                out.append((re.compile(src), tgt))
        return out
    except Exception:          # older transformers: no renaming layer
        return []


def _loader_mapping(model):
    """transformers' loading rules for this model: renames AND converters (e.g. per-expert MoE weights
    fused into one [experts, …] tensor). None on versions without the loading-mapping API."""
    try:
        from transformers.conversion_mapping import WeightRenaming, get_model_conversion_mapping
        from transformers.core_model_loading import WeightConverter, rename_source_key
        conv = get_model_conversion_mapping(model)
        return (rename_source_key, [t for t in conv if isinstance(t, WeightRenaming)],
                [t for t in conv if isinstance(t, WeightConverter)], model.base_model_prefix, model.state_dict())
    except Exception:
        return None


# Quantised checkpoints store a weight as packed data + side tensors (MXFP4, GPTQ/AWQ, bitsandbytes, FP8)
_QUANT_DATA = re.compile(r"(_blocks|\.qweight)$")
_QUANT_META = re.compile(r"(_scales|\.scales|\.qzeros|\.g_idx|\.absmax|\.quant_map|\.quant_state.*|\.nested_absmax|"
                         r"\.nested_quant_map|\.weight_scale(_inv)?|\.input_scale)$")


def _to_fake(model, fake_mode):
    """Swap a model's parameters / buffers for fake CPU tensors of `fake_mode` (shapes only, no memory), matching
    the fake inputs used for tracing."""
    import torch
    with fake_mode:
        for mod in model.modules():
            for name, p in list(mod.named_parameters(recurse=False)):
                setattr(mod, name, torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device="cpu"), requires_grad=False))
            for name, b in list(mod.named_buffers(recurse=False)):
                if b is not None:
                    mod._buffers[name] = torch.zeros(b.shape, dtype=b.dtype, device="cpu")


def is_timm_config(cfg: dict) -> bool:
    """timm's config.json: {"architecture": "resnet18", "num_classes": …, "pretrained_cfg": {…}}, no model_type."""
    return bool(cfg) and not cfg.get("model_type") and isinstance(cfg.get("architecture"), str) and \
        ("pretrained_cfg" in cfg or "num_classes" in cfg)


def has_model_code(cfg: dict) -> bool:
    """Does the repo's own code (auto_map) provide a model class, not just a config / tokenizer / processor?"""
    am = (cfg or {}).get("auto_map") or {}
    return any(k.startswith(("AutoModel", "AutoModelFor")) for k in am)


def family_prefix(class_names) -> str:
    """Shared model-family prefix of a model's own classes ("EmbeddingGemma2" for EmbeddingGemma2Attention,
    EmbeddingGemma2MLP, ...), so a family name containing e.g. "Embedding" doesn't decide every layer's kind."""
    import os
    names = sorted(set(class_names))
    if len(names) < 2:
        return ""
    p = os.path.commonprefix(names)
    # cut back to a CamelCase boundary that every name continues after
    while p and not all(len(n) > len(p) and (n[len(p)].isupper()) for n in names):
        p = p[:-1]
    return p


def kind_from_class(cls: str | None, prefix: str = "") -> str | None:
    if not cls:
        return None
    if prefix and cls.startswith(prefix) and len(cls) > len(prefix):
        cls = cls[len(prefix):]
    for pat, kind in _CLASS_KIND_RULES:
        if pat.search(cls):
            return kind
    return None


def _opname(target) -> str:
    if target is operator.getitem:
        return "getitem"
    return getattr(target, "_opname", None) or getattr(target, "__name__", str(target))


# ---------------------------------------------------------------------------
# Layer types from what modules compute (the traced ATen ops), not from names
# ---------------------------------------------------------------------------
_SOFTMAX = {"softmax", "_softmax", "_safe_softmax"}
_SCORES = {"matmul", "bmm", "baddbmm", "einsum"}
_FUSED_ATTN = {"scaled_dot_product_attention", "_scaled_dot_product_attention_math", "_scaled_dot_product_flash_attention",
               "_scaled_dot_product_efficient_attention", "_scaled_dot_product_flash_attention_for_cpu",
               "flex_attention", "_flash_attention_forward"}
_ACT = {"gelu", "gelu_", "silu", "silu_", "relu", "relu_", "relu6", "tanh", "sigmoid", "mish", "softplus",
        "hardswish", "hardsigmoid", "elu", "leaky_relu", "glu", "selu", "celu"}
_NORM = {"layer_norm", "native_layer_norm", "rms_norm", "_fused_rms_norm", "group_norm", "native_group_norm",
         "batch_norm", "native_batch_norm", "_native_batch_norm_legit_no_training", "instance_norm"}
_SCAN = {"conv1d", "convolution", "_convolution", "conv_depthwise2d"}
_CONV = {"conv1d", "conv2d", "conv3d", "convolution", "_convolution", "conv_depthwise2d", "conv_transpose2d"}


def analyze_ops(ep, blocks, leaf, vec_only, hidden) -> dict:
    """Execution order and layer type of every module, from a torch.export program.

    attention core: a module that itself runs softmax on a product of two activations (q·kᵀ), or fused attention
    MLP core:       the module that applies a nonlinearity (the parent, when that is a weightless activation module)
    SSM core:       a module running a causal convolution together with exp / cumsum (selective scan)
    Modules inside a core take its type. Others take the type of the residual sub-layer they run in: within each
    block, the residual additions (an add onto the hidden-state stream) split it into sub-layers, and a sub-layer is
    attention / MLP / SSM if it contains exactly one of those cores (BERT's SelfOutput, MoE routers, T5 sub-layers).
    Norms are modules that normalise (layer / RMS norm ops, or rsqrt with only per-channel weights); embeddings run
    an index lookup."""
    nodes = [n for n in ep.graph.nodes if n.op == "call_function"]
    blocks = set(blocks)
    order, last, own, stacks = {}, {}, {}, {}
    block_idx = []
    for i, n in enumerate(nodes):
        st = [_norm_path(p) for p, _ in (n.meta.get("nn_module_stack") or {}).values()]
        stacks[n] = st
        for p in st:
            order.setdefault(p, i)
            last[p] = i
        if any(p in blocks for p in st):
            block_idx.append(i)
        if st:
            own.setdefault(st[-1], set()).add(_opname(n.target))

    def is_ancestor_of_block(p):
        return any(b == p or b.startswith(p + ".") if p else True for b in blocks)

    attn = {p for p, ops in own.items() if not is_ancestor_of_block(p) and
            (ops & _FUSED_ATTN or (ops & _SOFTMAX and ops & _SCORES))}
    inside = lambda p, cores: next((c for c in cores if p == c or p.startswith(c + ".")), None)   # noqa: E731
    ssm = {p for p, ops in own.items() if not is_ancestor_of_block(p) and ops & _SCAN and ops & {"exp", "cumsum"}
           and not inside(p, attn)}
    mlp = set()
    for p, ops in own.items():
        if ops & _ACT and not is_ancestor_of_block(p) and not inside(p, attn) and not inside(p, ssm):
            core = p.rpartition(".")[0] if (p in leaf and p not in vec_only and ops <= (_ACT | {"pow", "mul", "add", "div", "erf", "sub", "to", "_to_copy"})) else p
            if not is_ancestor_of_block(core):
                mlp.add(core)

    # residual sub-layers inside each block
    seg_kind: dict = {}          # (block, segment index) -> set of core kinds
    node_seg: dict = {}
    for b in blocks:
        in_b = [n for n in nodes if any(p == b for p in stacks[n])]
        if not in_b:
            continue
        mine = set(in_b)
        stream = set()
        for n in in_b:
            for a in n.all_input_nodes:
                v = a.meta.get("val")
                if a not in mine and hasattr(v, "shape") and len(v.shape) == 3 and hidden and v.shape[-1] == hidden:
                    stream.add(a)
        seg = 0
        for n in in_b:
            op = _opname(n.target)
            ins = n.all_input_nodes
            node_seg[n] = (b, seg)      # a residual add belongs to the sub-layer it closes
            if op in ("add", "add_") and any(a in stream for a in ins):
                seg += 1
                stream.add(n)
            elif (op in _PASSTHROUGH or op in _NORM) and ins and ins[0] in stream:
                stream.add(n)
            st = stacks[n]
            for cores, k in ((attn, "attention"), (mlp, "mlp"), (ssm, "ssm")):
                if any(inside(p, cores) for p in st):
                    seg_kind.setdefault((b, seg), set()).add(k)

    mod_segs: dict = {}
    for n, key in node_seg.items():
        if stacks[n]:
            mod_segs.setdefault(stacks[n][-1], set()).add(key)

    kinds: dict = {}
    for p, ops in own.items():
        if not p or p in blocks:
            continue
        if ("embedding" in ops or "embedding_bag" in ops) and (c := inside(p, attn)):
            kinds[p] = ("attention", f"position-bias lookup inside {c}")
        elif "embedding" in ops or "embedding_bag" in ops:
            kinds[p] = ("embedding", "runs an index lookup")
        elif ops & _NORM or (p in leaf and ops & {"mean", "var", "var_mean", "std"} and ops & {"rsqrt", "sqrt", "pow"}) \
                or (p in vec_only and "rsqrt" in ops):          # mean of squares, then an inverse root = a norm
            kinds[p] = ("norm", "normalises its input")
        elif p in leaf and p not in vec_only and ops & _ACT and not inside(p, attn) and p not in mlp:
            kinds[p] = ("activation", "applies a nonlinearity")
        elif (c := inside(p, attn)):
            kinds[p] = ("attention", f"part of {c}, which runs softmax(q·kᵀ)")
        elif (c := inside(p, ssm)):
            kinds[p] = ("ssm", f"part of {c}, which runs a selective scan")
        elif ops & _CONV and any(p.startswith(b + ".") for b in blocks):
            kinds[p] = ("other", "a convolution inside a block")
        elif (c := inside(p, mlp)):
            kinds[p] = ("mlp", f"part of {c}, which applies the nonlinearity")
        else:
            ks = set().union(*(seg_kind.get(k, set()) for k in mod_segs.get(p, ()))) if mod_segs.get(p) else set()
            if len(ks) == 1:
                k = ks.pop()
                kinds[p] = (k, f"runs in the block's {k} sub-layer (between residual additions)")
    # outside the blocks: what runs entirely before the first block prepares the input (embedding stage),
    # what runs after the last block produces the output (head); norms and activations keep their type
    if block_idx:
        first_b, last_b = min(block_idx), max(block_idx)
        for p in order:
            if not p or p in blocks or is_ancestor_of_block(p) or any(p.startswith(b + ".") for b in blocks):
                continue
            k = kinds.get(p, (None,))[0]
            if k in ("norm", "activation"):
                continue
            if order[p] > last_b:
                kinds[p] = ("head", "runs after the last block, producing the output")
            elif last[p] < first_b and k is None:
                kinds[p] = ("embedding", "prepares the input before the first block")

    # containers: the one type all their typed descendants share (norms aside)
    for p in list(order):
        if p in kinds or not p or is_ancestor_of_block(p) and p not in blocks:
            continue
        ks = {k for q, (k, _) in kinds.items() if q.startswith(p + ".") and k not in ("norm", "activation")}
        if len(ks) == 1 and p not in blocks:
            k = ks.pop()
            kinds[p] = (k, f"everything in it is {k}")
    return {"order": order, "kinds": kinds}


def _norm_path(p: str) -> str:
    p = re.sub(r"^L\['self'\]\.?|^L__self___?", "", p)
    p = re.sub(r"\[(\d+)\]", r".\1", p)
    p = re.sub(r"\['([^']+)'\]", r".\1", p)
    return p.strip(".")


class ArchInfo:
    def __init__(self, cfg: dict, allow_remote_code: tuple[str, str] | None = None, processor_source: str | None = None):
        self.remote = allow_remote_code      # (repo_id, commit_sha) or None
        self.processor_source = processor_source
        self.error: str | None = None
        self.arch_name: str | None = None
        self.classes: dict[str, str] = {}
        self.param_names: set[str] = set()
        self.blocks: list[str] = []
        self.family_prefix = ""
        self.buffer_names: set[str] = set()
        self._strip, self._add = "", ""
        self._renames: list = []            # transformers' own checkpoint-key renames (v5+)
        self._loader_map = None
        self._inv: dict[str, str] = {}      # model path -> checkpoint (tree) path, for renamed keys
        self._graph: dict | None = None
        self._ops: dict | None = None
        self._lock = threading.Lock()
        try:
            self._build(cfg)
        except Exception as e:  # unknown architecture, bad config, ...
            self.error = f"{type(e).__name__}: {e}"
            self.model = None

    @property
    def ok(self) -> bool:
        return self.error is None

    # ------------------------------------------------------------------
    def _build(self, cfg: dict):
        import torch
        import transformers
        from torch._subclasses.fake_tensor import FakeTensorMode
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        if is_timm_config(cfg):
            # timm (PyTorch Image Models): config.json names the architecture; timm builds it
            try:
                import timm
            except ImportError as e:
                raise ValueError("this is a timm model: pip install timm to rebuild and trace it") from e
            self.timm_cfg = cfg
            self._fake = FakeTensorMode(allow_non_fake_inputs=True)
            # built on the meta device (no memory); timm's constructors turn a few small schedules into Python
            # numbers (drop-path rates: torch.linspace(...).item()), so those are computed on the CPU
            orig = {f: getattr(torch, f) for f in ("linspace", "arange", "logspace")}

            def on_cpu(fn):
                def wrapped(*a, **k):
                    k.setdefault("device", "cpu")
                    return fn(*a, **k)
                return wrapped
            try:
                for f, fn in orig.items():
                    setattr(torch, f, on_cpu(fn))
                with torch.device("meta"):
                    model = timm.create_model(cfg["architecture"], pretrained=False, num_classes=cfg.get("num_classes", 1000),
                                              **(cfg.get("model_args") or {}))
            finally:
                for f, fn in orig.items():
                    setattr(torch, f, fn)
            _to_fake(model, self._fake)
            return self._finish(model)

        model_type = cfg.get("model_type")
        if not model_type and cfg.get("gguf_architecture"):
            raise ValueError(f"transformers can't map the GGUF architecture '{cfg['gguf_architecture']}', and the file "
                             "doesn't name the model it was converted from, so it can't be rebuilt and traced. The module "
                             "tree, parameters and weight values still come from the file.")
        if not model_type:
            arch = (cfg.get("architectures") or ["?"])[0]
            if cfg.get("auto_map"):
                raise ValueError(f"config.json names no built-in model_type (custom architecture {arch} via its own code): "
                                 "enable 'Run this repo's code' (Docker only)")
            raise ValueError("config.json has no model_type, so the architecture is unknown" if cfg else
                             "no config.json, so the architecture is unknown")
        remote = model_type not in CONFIG_MAPPING
        if remote and not has_model_code(cfg):
            # e.g. repos made for vLLM / SGLang: auto_map registers only the config / tokenizer
            what = f" (its code only provides: {', '.join(sorted((cfg.get('auto_map') or {}).keys()))})" if cfg.get("auto_map") else ""
            raise ValueError(f"transformers has no built-in architecture '{model_type}', and this repo ships no model code "
                             f"for transformers{what}. It is meant for an inference engine (vLLM, SGLang, …), so the "
                             "model can't be rebuilt or traced here, even with its own code enabled.")
        if remote and not self.remote:
            raise ValueError(f"transformers has no built-in architecture '{model_type}'. It ships its own modelling code: "
                             "enable 'Run this repo's code' (Docker only).")

        if remote:
            repo, sha = self.remote
            config = transformers.AutoConfig.from_pretrained(repo, revision=sha, trust_remote_code=True)
        else:
            rest = {k: v for k, v in cfg.items() if k != "model_type"}
            config = transformers.AutoConfig.for_model(model_type, **rest)
        for c in [config] + [getattr(config, s, None) for s in ("text_config", "vision_config", "audio_config")]:
            if c is not None:
                c._attn_implementation = "eager"   # explicit matmul/softmax instead of one fused op
                # MoE: batched matmul over each token's chosen experts. The default grouped-matmul kernel inspects
                # memory pointers (fake tensors have none) and the plain loop skips empty experts (a data-dependent
                # branch export can't follow); batched_mm is the same computation with neither
                try:
                    c._experts_implementation = "batched_mm"
                except Exception:
                    pass
                c.use_cache = False

        archs = cfg.get("architectures") or []
        cls = getattr(transformers, archs[0], None) if archs else None
        self._fake = FakeTensorMode(allow_non_fake_inputs=True)
        with self._fake:
            if remote:
                model = transformers.AutoModelForCausalLM.from_config(config, trust_remote_code=True)
            elif cls is not None:
                model = cls(config)
            else:
                model = None
                for auto in (transformers.AutoModelForCausalLM, transformers.AutoModelForSeq2SeqLM, transformers.AutoModel):
                    try:
                        model = auto.from_config(config)
                        break
                    except ValueError:
                        continue
        return self._finish(model)

    def _finish(self, model):
        import torch
        model.eval()
        self.model = model
        self.arch_name = type(model).__name__

        mods = dict(model.named_modules())
        self.classes = {name: type(m).__name__ for name, m in mods.items()}
        own = {type(m).__name__ for m in mods.values() if type(m).__module__.startswith(type(model).__module__.rsplit(".", 1)[0])}
        self.family_prefix = family_prefix(own)
        self._renames = _checkpoint_renames(model)
        self._loader_map = _loader_mapping(model)     # transformers' own key -> parameter mapping (v5+)
        self.param_names = {n for n, _ in model.named_parameters(remove_duplicate=False)}
        self.buffer_names = {n for n, _ in model.named_buffers(remove_duplicate=False)}
        self.param_names |= self.buffer_names
        self.leaf = {n for n, m in mods.items() if next(m.children(), None) is None}
        self.vec_only = {n for n, m in mods.items()
                         if (ps := list(m.parameters(recurse=False))) and all(p.ndim <= 1 for p in ps)}
        self.with_params = {n for n, m in mods.items() if next(m.parameters(), None) is not None}
        blocks = [f"{n}.{i}" if n else str(i)
                  for n, m in mods.items() if isinstance(m, torch.nn.ModuleList) for i in range(len(m))]
        if getattr(self, "timm_cfg", None):
            # timm stacks blocks in nn.Sequential stages: a Sequential of >= 2 same-class modules with weights
            for n, m in mods.items():
                kids = list(m.named_children()) if isinstance(m, torch.nn.Sequential) else []
                if len(kids) >= 2 and len({type(c) for _, c in kids}) == 1 and next(kids[0][1].parameters(), None) is not None \
                        and next(kids[0][1].children(), None) is not None:
                    blocks += [f"{n}.{k}" if n else k for k, _ in kids]
        # keep only the outermost stacks: T5 blocks contain their own ModuleList of sub-layers
        self.blocks = [b for b in blocks if not any(b.startswith(o + ".") for o in blocks if o != b)]

    # ------------------------------------------------------------------
    # Mapping between checkpoint tensor names and the rebuilt model's names
    # (e.g. GPT-2 checkpoints say "h.0.attn" where the model says "transformer.h.0.attn").
    # ------------------------------------------------------------------
    def _rename(self, path: str) -> str:
        if not self._renames or not path:
            return path
        s = path + "."
        for pat, tgt in self._renames:
            s = pat.sub(tgt, s)
        return s.rstrip(".")

    def align(self, ckpt_names):
        ckpt_names = list(ckpt_names)
        votes: Counter = Counter()
        P = self.param_names
        for i, c0 in enumerate(ckpt_names):
            c = self._rename(c0)
            if i >= 300:
                break
            if c in P:
                votes[("", "")] += 1
                continue
            for p in P:
                if p.endswith("." + c):
                    votes[("", p[: -len(c)])] += 1
                    break
                if c.endswith("." + p):
                    votes[(c[: -len(p)], "")] += 1
                    break
        if votes:
            self._strip, self._add = votes.most_common(1)[0][0]
        if self._renames:      # reverse map for every checkpoint path and its parents
            for c in ckpt_names:
                parts = c.split(".")
                for k in range(1, len(parts) + 1):
                    tp = ".".join(parts[:k])
                    self._inv.setdefault(self.to_model(tp), tp)

    def param_for(self, name: str) -> tuple[str | None, str]:
        """A stored tensor -> (model parameter it loads into, "param" | "buffer" | "quant" | "unused"),
        using transformers' own loading rules when available."""
        target = None
        if self._loader_map is not None:
            fn, ren, conv, prefix, sd = self._loader_map
            try:
                target = fn(name, ren, conv, prefix, sd)[0]
            except Exception:
                target = None
        cands = [c for c in (target, self.to_model(name)) if c]
        for c in cands:
            if c in self.buffer_names:
                return c, "buffer"
            if c in self.param_names:
                return c, "param"
        for c in cands:      # quantised storage of a parameter
            if _QUANT_DATA.search(c):
                base = _QUANT_DATA.sub("", c)
                for b in (base, base + ".weight"):
                    if b in self.param_names:
                        return b, "param"
            if _QUANT_META.search(c):
                base = _QUANT_META.sub("", c)
                if any(b in self.param_names for b in (base, base + ".weight")):
                    return base, "quant"
        return None, "unused"

    def to_model(self, path: str) -> str:
        path = self._rename(path)
        if self._strip and path.startswith(self._strip):
            path = path[len(self._strip):]
        return self._add + path if path else self._add.rstrip(".")

    def to_tree(self, path: str) -> str | None:
        if path in self._inv:
            return self._inv[path]
        if self._inv:     # e.g. a weightless activation: nearest mapped parent + the rest of the path
            parts = path.split(".")
            for k in range(len(parts) - 1, 0, -1):
                parent = ".".join(parts[:k])
                if parent in self._inv:
                    return self._inv[parent] + "." + ".".join(parts[k:])
        if self._add:
            if not (path + ".").startswith(self._add):
                return None
            path = path[len(self._add):]
        return self._strip + path if path else self._strip.rstrip(".")

    def class_of(self, tree_path: str) -> str | None:
        return self.classes.get(self.to_model(tree_path))

    # ------------------------------------------------------------------
    # Data-flow tracing
    # ------------------------------------------------------------------
    def graph(self) -> dict:
        with self._lock:
            if self._graph is None:
                try:
                    self._graph = self._trace()
                except Exception as e:
                    self._graph = {"error": f"Tracing failed: {type(e).__name__}: {str(e)[:500]}"}
            return self._graph

    def op_info(self) -> dict:
        """{"order": module path -> execution index, "kinds": module path -> (kind, why)}, from the trace.
        Empty if the model can't be traced (then names / classes / shapes decide)."""
        self.graph()
        return self._ops or {"order": {}, "kinds": {}}

    def op_kind(self, tree_path: str):
        """(kind, why) of a module from the trace. A module that never runs on its own (weights used directly by
        its parent, or per-expert modules fused away) takes the type of its nearest traced ancestor."""
        if not tree_path:
            return None
        info = self.op_info()["kinds"]
        p = self.to_model(tree_path)
        while p:
            if p in info:
                return info[p]
            if p in self.blocks:
                return None
            p = p.rpartition(".")[0]
        return None

    def _trace(self) -> dict:
        if not self.ok:
            return {"error": self.error}
        ep, note = self._export()
        try:
            from model_viz.architecture.structure import hidden_size
            self._ops = analyze_ops(ep, self.blocks, self.leaf, self.vec_only, hidden_size(self.model))
        except Exception:      # never let the analysis break the graph
            self._ops = None
        g = graph_from_exported(ep, self.classes, self.leaf, self.with_params, self.blocks, self.to_tree)
        g["arch"] = self.arch_name
        if note:
            g["note"] = note
        return g

    def _processor_inputs(self):
        """Run the model's own processor on a blank image + its image placeholder, so the inputs have
        exactly the format this model expects (patches, position ids, …). None if there is no processor."""
        import torch
        import transformers
        from PIL import Image
        if not self.processor_source:
            return None, None
        try:
            proc = transformers.AutoProcessor.from_pretrained(self.processor_source)
        except Exception:
            return None, None                   # gated / no processor files: use the generic dummy image
        tok = getattr(proc, "image_token", None) or getattr(proc, "boi_token", None)
        if not tok or not hasattr(proc, "image_processor"):
            return None, None
        side = 224
        out = proc(text=[f"Describe {tok} briefly."], images=[Image.new("RGB", (side, side), (128, 128, 128))],
                   return_tensors="pt")
        import inspect
        accepts = set(inspect.signature(self.model.forward).parameters)
        kw = {}
        for k, v in out.items():
            if k in accepts and isinstance(v, torch.Tensor) and k != "attention_mask":
                kw[k] = self._fake.from_tensor(v)
        if "pixel_values" not in kw:
            return None, None
        n = int(out["input_ids"].shape[1]) if "input_ids" in out else 0
        return kw, f"Traced with the model's own processor on a blank {side}×{side} image ({n} tokens incl. image tokens)."

    def _audio_inputs(self, accepts, cfg):
        """Inputs for speech models: the model's own feature extractor on one second of silence (so the shape is
        exactly what it expects: log-mel frames for Whisper, raw samples for wav2vec2), else sizes from the config."""
        import numpy as np
        import torch
        import transformers
        kw, how = {}, None
        if self.processor_source:
            try:
                fe = transformers.AutoFeatureExtractor.from_pretrained(self.processor_source)
                sr = int(getattr(fe, "sampling_rate", 16000) or 16000)
                out = fe(np.zeros(sr, dtype=np.float32), sampling_rate=sr, return_tensors="pt")
                for k in ("input_features", "input_values"):
                    if k in out and k in accepts:
                        kw[k] = self._fake.from_tensor(out[k])
                if kw:
                    shape = tuple(next(iter(kw.values())).shape)
                    how = (f"Traced with 1 s of silence through the model's own feature extractor "
                           f"({type(fe).__name__}, {sr} Hz → {'×'.join(map(str, shape))}).")
            except Exception:
                kw = {}
        if not kw:
            with self._fake:
                if "input_features" in accepts:
                    mels = getattr(cfg, "num_mel_bins", None) or getattr(cfg, "feature_size", None) or 80
                    frames = 2 * (getattr(cfg, "max_source_positions", None) or 1500)
                    kw["input_features"] = torch.zeros(1, mels, frames)
                    how = f"Traced with an empty {mels}×{frames} spectrogram (no feature extractor found)."
                else:
                    kw["input_values"] = torch.zeros(1, 16000)
                    how = "Traced with 1 s of silence (16 kHz)."
        return kw, how

    def _export(self):
        """torch.export the fake model. Vision-language models also get a dummy image,
        so the vision encoder and projector appear in the graph."""
        import torch
        if getattr(self, "timm_cfg", None):
            size = tuple((self.timm_cfg.get("pretrained_cfg") or {}).get("input_size") or (3, 224, 224))
            with self._fake:
                x = torch.zeros(1, *size)
            return torch.export.export(self.model, (x,), strict=False), \
                f"timm model traced with one {'×'.join(map(str, size))} image (its pretrained input size)."

        import torch

        cfg = self.model.config
        vcfg = getattr(cfg, "vision_config", None)
        img_tok = getattr(cfg, "image_token_id", None) or getattr(cfg, "image_token_index", None)
        note = None
        vision_failed = False
        if vcfg is not None and img_tok is not None:
            try:
                kw, desc = self._processor_inputs()
                if kw:
                    return torch.export.export(self.model, (), kw, strict=False), desc
            except Exception as e:
                note = f"Vision part not traced ({type(e).__name__}: {str(e)[:160]}); showing the text path only."
                vision_failed = True
        if vcfg is not None and img_tok is not None and not vision_failed:
            size = getattr(vcfg, "image_size", 224)
            patch = getattr(vcfg, "patch_size", 14)
            n_img = getattr(cfg, "mm_tokens_per_image", None) or (size // patch) ** 2
            try:
                with self._fake:
                    ids = torch.cat([torch.full((1, n_img), img_tok, dtype=torch.long),
                                     torch.ones(1, 8, dtype=torch.long)], dim=1)
                    pix = torch.zeros(1, 3, size, size)
                return torch.export.export(self.model, (), {"input_ids": ids, "pixel_values": pix}, strict=False), \
                    f"Traced with a dummy {size}×{size} image ({n_img} image tokens) + 8 text tokens."
            except Exception as e:
                note = f"Vision part not traced ({type(e).__name__}: {str(e)[:160]}); showing the text path only."
                vision_failed = True
        import inspect
        accepts = set(inspect.signature(self.model.forward).parameters)
        kwargs = {}
        with self._fake:
            if "input_ids" in accepts:
                kwargs["input_ids"] = torch.zeros(1, 8, dtype=torch.long)
            if "pixel_values" in accepts and not vision_failed and (vcfg is not None or "input_ids" not in accepts):
                # image models (ViT), and dual encoders (SigLIP / CLIP) that need text + image
                c = vcfg if vcfg is not None else cfg
                size = getattr(c, "image_size", 224)
                size = size if isinstance(size, int) else size[0]
                kwargs["pixel_values"] = torch.zeros(1, getattr(c, "num_channels", 3), size, size)
        audio_note = None
        if not kwargs and ({"input_features", "input_values"} & accepts):
            # speech models (Whisper, wav2vec2, …): the model's own feature extractor on 1 s of silence
            kwargs, audio_note = self._audio_inputs(accepts, cfg)
        if not kwargs:
            raise ValueError(f"don't know which inputs {type(self.model).__name__}.forward needs")
        if "pixel_values" in kwargs and note is None:
            note = "Traced with a dummy image" + (" and 8 text tokens." if "input_ids" in kwargs else ".")
        if audio_note:
            note = audio_note
        if getattr(cfg, "is_encoder_decoder", False):
            # encoder-decoder (T5, BART, …): the decoder needs its own input
            with self._fake:
                kwargs["decoder_input_ids"] = torch.zeros(1, 4, dtype=torch.long)
            note = ((note + " ") if note else "") + ("Encoder-decoder model: the decoder was given 4 tokens." if audio_note or "pixel_values" in kwargs
                                                       else "Encoder-decoder model: traced with 8 encoder tokens and 4 decoder tokens.")
        return torch.export.export(self.model, (), kwargs, strict=False), note


def _dims(shape) -> list:
    """Shape as plain ints (symbolic sizes from real processor inputs become ints or their text)."""
    out = []
    for d in shape:
        try:
            out.append(int(d))
        except Exception:
            out.append(str(d))
    return out


def graph_from_exported(ep, classes, leaf, with_params, blocks, to_tree) -> dict:
    """Turn a torch.export ExportedProgram into the display graph (nodes + edges)."""
    sig = ep.graph_signature
    user_inputs = set(sig.user_inputs)
    fx_nodes = list(ep.graph.nodes)

    def owner(node):
        stack = [(_norm_path(p), c) for p, c in (node.meta.get("nn_module_stack") or {}).values()]
        for path, _ in stack:
            if path in leaf:
                return path, True
        return (stack[-1][0] if stack else ""), False

    # Leaf modules without weights that only reshape data (Dropout, Identity) are hidden.
    real_leaf = set()
    for n in fx_nodes:
        if n.op == "call_function":
            path, is_leaf = owner(n)
            if is_leaf and _opname(n.target) not in _PASSTHROUGH:
                real_leaf.add(path)

    disp: dict = {}         # fx node -> display id | "PASS" | "SRC" | None
    info: dict = {}         # display id -> node info
    order: list[str] = []

    def add_node(did, **kw):
        if did not in info:
            info[did] = kw
            order.append(did)

    for n in fx_nodes:
        val = n.meta.get("val")
        shape = _dims(val.shape) if hasattr(val, "shape") else None
        if n.op == "placeholder":
            if n.name in user_inputs:
                did = f"in:{n.name}"
                add_node(did, type="io", label=n.name, module="", shape=shape)
                disp[n] = did
            else:
                disp[n] = None   # weights / buffers live inside their module node
        elif n.op == "call_function":
            op = _opname(n.target)
            path, is_leaf = owner(n)
            if op in _PASSTHROUGH:
                # Even inside a module: a no-op cast like RMSNorm's .to(float32) can alias the
                # module's *input*, and the residual branch must point at the original tensor.
                disp[n] = "PASS"
            elif is_leaf and (path in real_leaf or path in with_params):
                did = f"mod:{path}"
                add_node(did, type="module", label=path.rsplit(".", 1)[-1], module=path,
                         cls=classes.get(path), shape=shape)
                info[did]["shape"] = shape   # last op inside the module = its output
                disp[n] = did
            elif op in _SHAPE_SOURCES:
                disp[n] = "SRC"
            else:
                did = f"op:{n.name}"
                add_node(did, type="op", label=op, module=path, cls=classes.get(path), shape=shape)
                disp[n] = did
        elif n.op == "output":
            add_node("out", type="io", label="output", module="", shape=None)
            disp[n] = "out"

    # Resolve each fx node to the display nodes that carry its value.
    frontier: dict = {}

    def front(n) -> frozenset:
        if n in frontier:
            return frontier[n]
        d = disp.get(n)
        if d is None or d == "SRC":
            res = frozenset()
        elif d == "PASS":
            res = frozenset().union(*(front(a) for a in n.all_input_nodes)) if n.all_input_nodes else frozenset()
        else:
            res = frozenset([d])
        frontier[n] = res
        return res

    edges: set = set()
    for n in fx_nodes:
        d = disp.get(n)
        if d in (None, "PASS", "SRC"):
            front(n)
            continue
        for a in n.all_input_nodes:
            for src in front(a):
                if src != d:
                    edges.add((src, d))
        front(n)

    # Keep the activation lineage: reachable from the embedding(s) and reaching the output.
    succ, pred = {}, {}
    for s, t in edges:
        succ.setdefault(s, set()).add(t)
        pred.setdefault(t, set()).add(s)
    # start at the first modules each input reaches (directly, or through ops such as
    # Gemma 4 masking image-token ids before the embedding lookup)
    starts, seen = set(), set()
    stack = [s for s in info if info[s]["type"] == "io" and s != "out"]
    while stack:
        for t in succ.get(stack.pop(), ()):
            if t in seen:
                continue
            seen.add(t)
            if info[t]["type"] == "module":
                starts.add(t)
            elif info[t]["type"] == "op":
                stack.append(t)

    def reach(seeds, nbrs):
        seen, stack = set(seeds), list(seeds)
        while stack:
            for m in nbrs.get(stack.pop(), ()):
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        return seen

    keep = reach(starts, succ) & reach(["out"], pred)
    keep |= {s for t in keep for s in pred.get(t, ()) if info[s]["type"] in ("module", "io")}

    nodes = []
    for did in order:
        if did not in keep:
            continue
        nd = {"id": did, **info[did]}
        mod = nd["module"]
        if nd["type"] == "op" and nd["label"] == "add" and mod in blocks:
            nd["residual"] = True
        nd["tree_path"] = to_tree(mod) if mod else None
        nodes.append(nd)
    return {
        "nodes": nodes,
        "edges": [[s, t] for s, t in sorted(edges) if s in keep and t in keep],
        "blocks": [{"path": b, "tree_path": to_tree(b), "cls": classes.get(b)} for b in blocks],
        "classes": {k: v for k, v in classes.items() if k},
    }
