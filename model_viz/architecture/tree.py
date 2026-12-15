"""Turn a flat list of tensor names into a module hierarchy, classify each
module (embedding / attention / mlp / norm / head) and summarise the model.

Classification, in priority order (the winning signal is recorded in `kind_by`):
  1. computation    - what the module does in a traced forward pass of the rebuilt model
                      (hf_arch.analyze_ops): softmax(q·kᵀ) -> attention, the nonlinearity's sub-layer -> mlp,
                      normalisation ops -> norm, index lookup -> embedding. Independent of names.
  2. module class   - class-name keywords of the rebuilt model (LlamaRMSNorm -> norm), when tracing failed
  3. name pattern   - q_proj, mlp, ln_f, ... only when there is no model at all (GGUF, bare .pt, JAX without config)
  4. tensor shape   - vocab-sized matrix -> embedding / head, 1-D-only module -> norm, ...
Children are ordered by when they run in the trace, then by the model's own registration order;
a name-based order is used only when no model could be rebuilt.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from model_viz.architecture.hf_arch import ArchInfo, kind_from_class
from model_viz.formats.loaders import ModelSource, TensorMeta

KINDS = ["embedding", "attention", "mlp", "norm", "head", "other", "ssm", "activation"]
# Modules without weights that are still worth showing (activation functions, rotary embeddings, ...)
_SKIP_WEIGHTLESS = re.compile(r"^(Dropout|Identity|ModuleList|ModuleDict|Sequential)$")

# Checked per name segment, from the leaf upwards; first match wins.
_KIND_RULES = [
    ("norm", re.compile(r"norm|^ln(_|\d|f|$)", re.I)),
    ("embedding", re.compile(r"embed|^wte$|^wpe$|tok_embeddings|word_embeddings|position_embeddings", re.I)),
    ("head", re.compile(r"^(lm_head|output|classifier|score|head)$", re.I)),
    ("attention", re.compile(r"attn|attention|^(q|k|v|o|qkv)_proj$|^(query|key|value)$|^w[qkvo]$|^in_proj", re.I)),
    ("mlp", re.compile(r"mlp|ffn|feed_forward|ffw|intermediate|^fc\d*$|^(gate|up|down)_proj$|^w[123]$|^c_fc$|dense_h_to_4h|dense_4h_to_h|experts", re.I)),
]
_SKIP_SEGMENTS = {"weight", "bias", "scale", "w", "b", "kernel", "embedding"}
# Top-level model classes say nothing about a single tensor (GPT2LMHeadModel would match "LMHead").
_MODEL_CLASS = re.compile(r"Model$|For[A-Z]\w+$")

# Display order of siblings (lower first). Specific patterns are listed before generic ones.
_ORDER_RULES = [
    # llama.cpp GGUF names (blk.N.attn_q ...)
    (re.compile(r"^token_embd$"), 0),
    (re.compile(r"^attn_norm$"), 10),
    (re.compile(r"^attn_q$"), 21), (re.compile(r"^attn_k$"), 22), (re.compile(r"^attn_v$"), 23),
    (re.compile(r"^attn_q_norm$"), 24), (re.compile(r"^attn_k_norm$"), 25), (re.compile(r"^attn_output$"), 28),
    (re.compile(r"^post_attention_norm$"), 30), (re.compile(r"^ffn_norm$"), 40),
    (re.compile(r"^ffn_gate$"), 51), (re.compile(r"^ffn_up$"), 52), (re.compile(r"^ffn_down$"), 53),
    (re.compile(r"^post_ffw_norm$"), 60), (re.compile(r"^output_norm$"), 80), (re.compile(r"^output$"), 90),
    (re.compile(r"post_attention_layernorm|^ln_2$|^norm2$|ffn_norm|pre_feedforward|pre_ffw", re.I), 40),
    (re.compile(r"post_feedforward|post_ffw", re.I), 60),
    (re.compile(r"post_attention_norm", re.I), 30),
    (re.compile(r"input_layernorm|^ln_1$|pre_attention|attention_norm|attn_norm|^norm1$", re.I), 10),
    (re.compile(r"embed|^wte$|^wpe$|tok_emb|word_emb|position_emb", re.I), 0),
    (re.compile(r"^(q_proj|query|wq)$", re.I), 21),
    (re.compile(r"^(k_proj|key|wk)$", re.I), 22),
    (re.compile(r"^(v_proj|value|wv)$", re.I), 23),
    (re.compile(r"q_norm|query_norm", re.I), 24),
    (re.compile(r"k_norm|key_norm", re.I), 25),
    (re.compile(r"^(o_proj|wo|out_proj)$", re.I), 28),
    (re.compile(r"attn|attention|qkv", re.I), 20),
    (re.compile(r"^(gate_proj|w1)$", re.I), 51),
    (re.compile(r"^(up_proj|w3|c_fc)$", re.I), 52),
    (re.compile(r"^(act_fn|act|activation|activation_fn)$", re.I), 52.5),
    (re.compile(r"rotary", re.I), 1),
    (re.compile(r"^(down_proj|w2|c_proj|linear)$", re.I), 53),
    (re.compile(r"mlp|ffn|feed_forward|intermediate", re.I), 50),
    (re.compile(r"^(lm_head|output|classifier|score)$", re.I), 90),
    (re.compile(r"norm|^ln_f$", re.I), 80),
    (re.compile(r"^weight$"), 1),
    (re.compile(r"^bias$"), 2),
]
_INDEXED = re.compile(r"^(.*\D)_(\d+)$")   # JAX-style "layer_12"


def _display_splitter(names):
    """Split `layer_12` into `layer`, `12` so JAX-style blocks group like `layers.12`.

    Only when there are several indices AND each one holds a whole block (>= 3 tensors);
    GPT-2's `ln_1` / `ln_2` are single norms and stay as they are.
    """
    ids = defaultdict(set)
    tensors_under = Counter()
    for n in names:
        segs = n.split(".")
        for i, seg in enumerate(segs[:-1]):
            m = _INDEXED.match(seg)
            if m:
                ids[m.group(1)].add(m.group(2))
                tensors_under[(m.group(1), ".".join(segs[: i + 1]))] += 1
    split = set()
    for prefix, idx in ids.items():
        sizes = [c for (p, _), c in tensors_under.items() if p == prefix]
        if len(idx) >= 2 and min(sizes) >= 3:
            split.add(prefix)

    def parts(name: str) -> list[str]:
        out = []
        for seg in name.split("."):
            m = _INDEXED.match(seg)
            out += [m.group(1), m.group(2)] if m and m.group(1) in split else [seg]
        return out
    return parts


def display_paths(names) -> dict[str, str]:
    """Checkpoint key -> tree path (with JAX-style layer_3 split into layer.3)."""
    split = _display_splitter(names)
    return {n: ".".join(split(n)) for n in names}


def _kind_by_name(parts: list[str]) -> str | None:
    for i in range(len(parts) - 1, -1, -1):
        seg = parts[i]
        if seg in _SKIP_SEGMENTS or seg.isdigit():
            continue
        for kind, pat in _KIND_RULES:
            if kind == "head" and i > 1:   # "output" deep inside a block isn't the LM head
                continue
            if pat.search(seg):
                return kind
    return None


def _kind_by_class(parts: list[str], arch: ArchInfo | None):
    """-> (kind, class that decided it, nearest known class). The nearest class is returned even
    when no rule matches it, so callers can avoid guessing for real classes they don't recognise."""
    if not arch or not arch.ok:
        return None, None, None
    nearest = None
    classes, to_model = getattr(arch, "classes", None), getattr(arch, "to_model", None)
    if classes and to_model:
        # walk up the MODEL's path (after transformers' key renames: ViT 'output.dense' is 'mlp.fc2')
        mparts = to_model(".".join(parts)).split(".")
        lookups = [classes.get(".".join(mparts[:i])) for i in range(len(mparts) - 1, 0, -1)]
    else:
        lookups = [arch.class_of(".".join(parts[:i])) for i in range(len(parts) - 1, 0, -1)]
    for cls in lookups:
        if cls and not _MODEL_CLASS.search(cls):
            nearest = nearest or cls
            k = kind_from_class(cls, getattr(arch, "family_prefix", ""))
            if k:
                return k, cls, nearest
    return None, None, nearest


def _kind_by_shape(shape, sibling_shapes, in_block, dims) -> str | None:
    H, V, F = dims
    if len(shape) <= 1:
        return "norm" if all(len(s) <= 1 for s in sibling_shapes) else None
    if V and V != H and V in shape:
        return "embedding"   # re-labelled "head" below if it comes after the blocks
    if in_block:
        return "mlp" if F and F in shape else "attention"
    return None


def model_dims(tensors: dict[str, TensorMeta], cfg: dict) -> tuple:
    H = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("d_model")
    V = cfg.get("vocab_size")
    F = cfg.get("intermediate_size") or cfg.get("n_inner")
    mats = [m.shape for m in tensors.values() if len(m.shape) >= 2]
    if mats and (not H or not V):
        biggest = max(mats, key=lambda s: (len(s) == 2, math.prod(s)))
        V, H = V or max(biggest), H or min(biggest)
    if not F and H:
        c = Counter(d for s in mats for d in s if d not in (H, V) and d > 1.5 * H)
        F = c.most_common(1)[0][0] if c else None
    return H, V, F


def _order_key(name: str):
    if name.isdigit():
        return (0, int(name))
    m = re.match(r"^(\d+)_[A-Za-z]", name)          # sentence-transformers stages: 1_Pooling, 2_Dense, ...
    if m:
        return (1, 200 + int(m.group(1)))
    for pat, rank in _ORDER_RULES:
        if pat.search(name):
            return (1, rank)
    return (1, 70)


# ---------------------------------------------------------------------------
# Quantised checkpoints: a stored tensor may pack several weights per element (4-bit weights in uint8 /
# int32), and side tensors (scales, zero points) aren't parameters. Read from the model's own
# quantization_config, so counts are the model's real parameter count.
# ---------------------------------------------------------------------------
_Q_META = re.compile(r"(weight_scale|weight_zero_point|weight_global_scale|weight_shape|input_scale|weight_scale_inv|"
                     r"_scales|\.scales|\.qzeros|\.g_idx|\.absmax|\.quant_map|\.quant_state.*|\.nested_absmax|"
                     r"\.nested_quant_map)$")
_Q_PACKED = re.compile(r"(weight_packed|_blocks|\.qweight)$")
_DTYPE_BITS = {"U8": 8, "I8": 8, "I16": 16, "U16": 16, "I32": 32, "U32": 32}


def quant_scheme(config: dict | None) -> dict | None:
    """{"method", "bits", "label"} from config.json's quantization_config (top level or text_config)."""
    config = config or {}
    q = config.get("quantization_config") or (config.get("text_config") or {}).get("quantization_config")
    if not isinstance(q, dict):
        return None
    method = q.get("quant_method") or ("compressed-tensors" if "config_groups" in q else "unknown")
    bits = q.get("bits") or q.get("w_bit")
    if not bits and isinstance(q.get("config_groups"), dict):
        bits = min((g.get("weights") or {}).get("num_bits") or 99 for g in q["config_groups"].values())
        bits = None if bits == 99 else bits
    if not bits and (method == "mxfp4" or "mxfp4" in str(q.get("format", ""))):
        bits = 4
    if not bits and (q.get("load_in_4bit") or q.get("_load_in_4bit")):
        bits = 4
    fmt = q.get("format") or q.get("quant_type") or q.get("bnb_4bit_quant_type") or ""
    label = " ".join(str(x) for x in (f"{bits}-bit" if bits else None, fmt or method) if x)
    return {"method": method, "bits": bits, "label": label}


def logical_numel(name: str, meta: TensorMeta, scheme: dict | None) -> int:
    """Real number of parameters a stored tensor holds (0 for quantisation side data)."""
    if not scheme:
        return meta.numel
    if _Q_META.search(name):
        return 0
    bits, store = scheme.get("bits"), _DTYPE_BITS.get(meta.dtype)
    if bits and store and store > bits and (_Q_PACKED.search(name) or
                                            (scheme["method"] == "bitsandbytes" and name.endswith(".weight"))):
        return meta.numel * (store // bits)
    return meta.numel


def build_tree(tensors: dict[str, TensorMeta], arch: ArchInfo | None = None, cfg: dict | None = None,
               pipeline: list | None = None) -> dict:
    scheme = quant_scheme(cfg)
    cfg = _flat_cfg(cfg or {})
    dims = model_dims(tensors, cfg)
    split = _display_splitter(tensors)

    entries = []
    for name, meta in tensors.items():
        entries.append((split(name), name, meta))
    by_module = defaultdict(list)
    for parts, _, meta in entries:
        by_module[tuple(parts[:-1])].append(meta.shape)

    root: dict = {"name": "", "path": "", "children": {}}
    for parts, name, meta in entries:
        node = root
        for i, part in enumerate(parts):
            node = node["children"].setdefault(
                part, {"name": part, "path": ".".join(parts[: i + 1]), "children": {}})
        ok = _op_kind(arch, ".".join(parts[:-1]))
        kind, cls, nearest = (ok[0], None, None) if ok else _kind_by_class(parts, arch)
        by = f"computation: {ok[1]}" if ok else (f"module class {cls}" if kind else None)
        if not kind:
            kind = _kind_by_name(parts)
            by = "name pattern" if kind else None
        if not kind and nearest:
            # the real module class is known but isn't one we have a rule for:
            # say so instead of guessing from shapes (which mislabelled Mamba as attention / MLP)
            kind, by = "other", f"module class {nearest} (no type rule)"
        if not kind:
            in_block = any(p.isdigit() for p in parts[:-1])
            kind = _kind_by_shape(meta.shape, by_module[tuple(parts[:-1])], in_block, dims)
            by = "tensor shape" if kind else None
        node.update(tensor={"dtype": meta.dtype, "shape": list(meta.shape), "key": name},
                    kind=kind or "other", kind_by=by or "unrecognised", params=logical_numel(name, meta, scheme),
                    bytes=meta.nbytes, **({"quant_data": True} if scheme and _Q_META.search(name) else {}))

    _add_weightless(root, arch)
    for st in pipeline or []:            # sentence-transformers stages without weights (Pooling, Normalize)
        node = root["children"].get(st["name"])
        if node is None:
            root["children"][st["name"]] = {"name": st["name"], "path": st["name"], "children": {},
                                            "weightless": st["type"], "info": st["config"]}
        else:                            # Dense: has weights; remember what it is
            node["stage"] = st

    order_key = _exec_order(arch)

    def finish(node: dict) -> dict:
        kids = [finish(c) for c in sorted(node["children"].values(), key=order_key)]
        out = {"name": node["name"], "path": node["path"]}
        cls = arch.class_of(node["path"]) if arch and arch.ok and node["path"] else None
        if cls:
            out["cls"] = cls
        if node.get("weightless"):
            wc = node["weightless"]
            ok = _op_kind(arch, node["path"])
            out.update(cls=wc, weightless=True, params=0, bytes=0,
                       kind=ok[0] if ok else kind_from_class(wc, getattr(arch, "family_prefix", "")) or "other",
                       kind_by=f"computation: {ok[1]}" if ok else f"module class {wc} (no weights)")
            if node.get("info") is not None:
                out["info"] = node["info"]
            return out
        if "tensor" in node:
            for k in ("kind", "kind_by", "params", "bytes", "tensor"):
                out[k] = node[k]
            return out
        out["children"] = kids
        out["params"] = sum(k["params"] for k in kids)
        out["bytes"] = sum(k["bytes"] for k in kids)

        # A bias / extra tensor nothing recognised takes the type of its module's other tensors.
        weighted = [k for k in kids if not k.get("weightless")]     # weightless modules don't decide a parent's type
        tensor_kinds = {k["kind"] for k in weighted if "tensor" in k and k["kind"] != "other"}
        if len(tensor_kinds) == 1:
            for k in kids:
                if "tensor" in k and k["kind"] == "other":
                    k["kind"], k["kind_by"] = next(iter(tensor_kinds)), "sibling tensor"

        kinds = {k["kind"] for k in weighted}
        if len(kinds) == 1 and not kinds & {"block", "mixed"}:
            out["kind"] = kinds.pop()
        elif node["name"].isdigit() and not _sublayer_kind(arch, node["path"], cls):
            out["kind"] = "block"
        elif node["name"].isdigit():
            # a numbered sub-layer inside a block (T5's layer.0 = attention, layer.1 = MLP)
            out["kind"] = _sublayer_kind(arch, node["path"], cls)
        else:
            # mixed children (e.g. attention holding q_norm): what the module computes, else its class / name
            ok = _op_kind(arch, node["path"])
            own = ok[0] if ok else (kind_from_class(cls, getattr(arch, "family_prefix", ""))
                                    if cls and not _MODEL_CLASS.search(cls) else None)
            # full path, so a block's "output" isn't mistaken for the model's output head
            out["kind"] = own or _kind_by_name(node["path"].split(".")) or "mixed"
        out["repeated"] = len(kids) > 1 and all(k["name"].isdigit() for k in kids)
        if node.get("stage"):            # a sentence-transformers stage with weights (Dense)
            out.update(cls=node["stage"]["type"], info=node["stage"]["config"], kind="head", stage=True)
            _mark(out, "head", f"sentence-transformers {node['stage']['type']} stage")
        return out

    tree = finish(root)
    tree["name"] = "model"
    _relabel_heads(tree)
    return tree


def _op_kind(arch, tree_path: str):
    """(kind, why) from the traced computation, or None (no model / tracing failed / not typed)."""
    if not tree_path or arch is None or not getattr(arch, "ok", False) or not hasattr(arch, "op_kind"):
        return None
    try:
        return arch.op_kind(tree_path)
    except Exception:
        return None


def _sublayer_kind(arch, tree_path: str, cls):
    """Kind of a numbered entry that is NOT a top-level block (a sub-layer list inside a block)."""
    if arch is None or not getattr(arch, "ok", False) or not hasattr(arch, "to_model") or not getattr(arch, "blocks", None):
        return None
    if arch.to_model(tree_path) in arch.blocks:
        return None
    ok = _op_kind(arch, tree_path)
    k = ok[0] if ok else kind_from_class(cls, getattr(arch, "family_prefix", ""))
    return k if k in ("attention", "mlp", "ssm") else None


def _exec_order(arch):
    """Sort key for a module's children: numbered entries by number; then the order they run in the trace;
    then the model's registration order; a name-based order only when there is no model."""
    order, reg = {}, {}
    if arch is not None and getattr(arch, "ok", False) and hasattr(arch, "to_model"):
        if hasattr(arch, "op_info"):
            try:
                order = arch.op_info()["order"]
            except Exception:
                order = {}
        reg = {p: i for i, p in enumerate(getattr(arch, "classes", {}) or {})}

    def key(c):
        name = c["name"]
        if name.isdigit():
            return (0, int(name), 0)
        if order or reg:
            mp = arch.to_model(c["path"])
            if mp in order:
                return (1, order[mp], 0)
            if mp in reg:
                return (2, reg[mp], 0)
        return (3,) + _order_key(name)
    return key


def _mark(n: dict, kind: str, by: str):
    for c in n.get("children", []):
        if "tensor" in c:
            c["kind"], c["kind_by"] = kind, by
        else:
            c["kind"] = kind
            _mark(c, kind, by)


def _add_weightless(root: dict, arch):
    """Insert weightless leaf modules of the rebuilt model (act_fn, rotary_emb, ...) under their
    parents, so the tree shows the whole architecture, not only what has weights."""
    if not arch or not getattr(arch, "ok", False) or not getattr(arch, "classes", None):
        return
    leaf, with_params = getattr(arch, "leaf", set()), getattr(arch, "with_params", set())
    for mpath in sorted(leaf):
        cls = arch.classes.get(mpath)
        if not cls or mpath in with_params or _SKIP_WEIGHTLESS.search(cls):
            continue
        tpath = arch.to_tree(mpath)
        if not tpath:
            continue
        parts = tpath.split(".")
        node, i = root, 0
        while i < len(parts) - 1 and parts[i] in node["children"] and "tensor" not in node["children"][parts[i]]:
            node = node["children"][parts[i]]
            i += 1
        if node is root and i == 0 and len(parts) > 1:
            continue
        # renamed models: the parent may not exist under the file's names; attach to the nearest one
        name = ".".join(parts[i:])
        if name not in node["children"]:
            node["children"][name] = {"name": name, "path": tpath, "children": {}, "weightless": cls}


def _relabel_heads(tree: dict):
    """A vocab-sized matrix found by shape after the transformer blocks is the output head."""
    seen_block = False

    def walk(n):
        nonlocal seen_block
        if n.get("repeated") and n["path"]:
            seen_block = True
        if "tensor" in n or n.get("weightless") or n.get("stage"):
            if "tensor" in n and seen_block and n["kind"] == "embedding" and n["kind_by"] == "tensor shape":
                n["kind"] = "head"
            return
        for c in n["children"]:
            walk(c)
        kinds = {c["kind"] for c in n["children"] if not c.get("weightless")}
        if len(kinds) == 1 and not kinds & {"block", "mixed"} and n["kind"] != "block":
            n["kind"] = next(iter(kinds))
    walk(tree)


def _flat_cfg(cfg: dict) -> dict:
    cfg = dict(cfg)
    for sub in ("text_config", "llm_config", "language_config"):
        if isinstance(cfg.get(sub), dict):
            cfg = {**cfg, **cfg[sub]}
    return cfg


def _cfg_pick(cfg: dict, *keys):
    for k in keys:
        if cfg.get(k) is not None:
            return cfg[k]
    return None


def summarize(src: ModelSource, arch: ArchInfo | None = None) -> dict:
    scheme = quant_scheme(src.config)
    cfg = _flat_cfg(src.config)
    dtypes: Counter = Counter()
    for m in src.tensors.values():
        dtypes[m.dtype] += m.numel

    config = {
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "hidden_size": _cfg_pick(cfg, "hidden_size", "n_embd", "d_model", "dim"),
        "num_layers": _cfg_pick(cfg, "num_hidden_layers", "n_layer", "num_layers", "n_layers"),
        "num_heads": _cfg_pick(cfg, "num_attention_heads", "n_head", "n_heads"),
        "num_kv_heads": _cfg_pick(cfg, "num_key_value_heads", "n_kv_heads", "num_kv_heads"),
        "head_dim": cfg.get("head_dim"),
        "intermediate_size": _cfg_pick(cfg, "intermediate_size", "n_inner", "ffn_dim"),
        "vocab_size": cfg.get("vocab_size"),
        "context_length": _cfg_pick(cfg, "max_position_embeddings", "n_positions", "n_ctx", "max_seq_len"),
        "dtype": _cfg_pick(cfg, "torch_dtype", "dtype") or (f"GGUF {cfg['gguf_architecture']}" if cfg.get("gguf_architecture") else None),
        "tie_word_embeddings": cfg.get("tie_word_embeddings"),
        "activation": _cfg_pick(cfg, "hidden_act", "hidden_activation", "activation_function", "activation", "hidden_act_fn"),
    }
    for st in getattr(src, "st_pipeline", None) or []:
        c = st["config"]
        if st["type"] == "Pooling":
            modes = [k.removeprefix("pooling_mode_").removesuffix("_tokens") for k, v in c.items() if k.startswith("pooling_mode_") and v]
            config["pooling"] = ", ".join(modes) or None
            config["embedding_dim"] = c.get("word_embedding_dimension")
        elif st["type"] == "Dense" and c.get("out_features"):
            config["embedding_dim"] = c["out_features"]
        elif st["type"] == "Normalize":
            config["normalized"] = True
    inferred = []
    H, V, F = model_dims(src.tensors, cfg)
    for key, val in (("hidden_size", H), ("vocab_size", V), ("intermediate_size", F)):
        if config[key] is None and val:
            config[key] = val
            inferred.append(key)

    # what the stored tensors are, according to the architecture: trainable parameters, buffers
    # (stored non-trainable values), or tensors this architecture never reads (e.g. an unused head)
    breakdown = None
    if arch is not None and getattr(arch, "ok", False) and getattr(arch, "buffer_names", None) is not None \
            and hasattr(arch, "to_model"):
        bufs, params, unused, quant, unused_names = 0, 0, 0, 0, []
        for n, m in src.tensors.items():
            if hasattr(arch, "param_for"):
                _, what = arch.param_for(n)
            else:
                mp = arch.to_model(n)
                alts = {mp, re.sub(r"\.gamma$", ".weight", mp), re.sub(r"\.beta$", ".bias", mp)}
                what = "buffer" if alts & arch.buffer_names else "param" if alts & arch.param_names else "unused"
            if what == "param" and scheme and _Q_META.search(n):
                what = "quant"
            if what == "buffer":
                bufs += m.numel
            elif what == "param":
                params += logical_numel(n, m, scheme)
            elif what == "quant":
                quant += m.numel
            else:
                unused += m.numel
                unused_names.append(n)
        breakdown = {"parameters": params, "buffers": bufs, "unused": unused, "quantization": quant, "unused_names": unused_names[:20],
                     "unused_count": len(unused_names)}
    return {
        "breakdown": breakdown,
        "source": src.label,
        "source_kind": src.kind,
        "files": src.files,
        "num_tensors": len(src.tensors),
        "total_params": sum(logical_numel(n, m, scheme) for n, m in src.tensors.items()),
        "stored_values": sum(m.numel for m in src.tensors.values()),
        "quantization": None if not scheme else {
            **scheme,
            "packed_tensors": sum(1 for n in src.tensors if _Q_PACKED.search(n)),
            "side_values": sum(m.numel for n, m in src.tensors.items() if _Q_META.search(n)),
        },
        "total_bytes": sum(m.nbytes for m in src.tensors.values()),
        "params_by_dtype": dict(dtypes.most_common()),
        "config": config,
        "inferred": inferred,
        "arch": {
            "available": bool(arch and arch.ok),
            "name": arch.arch_name if arch else None,
            "reason": (arch.error if arch else "no config.json") if not (arch and arch.ok) else None,
        },
        "raw_config": src.config,
    }
