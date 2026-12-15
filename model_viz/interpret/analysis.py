"""Look inside a forward pass ("Activations" tab).

  * tokenize      how a prompt is split into tokens (tokenizer only, no weights)
  * analyze       one forward pass of the loaded model (shared with steering, so live
                  weight edits are included) returning, per layer:
                    - logit lens: the top predicted next tokens if the model stopped at
                      that layer (final norm + LM head applied to the hidden state)
                    - the probability / rank of the model's final prediction at each layer
                    - hidden-state (residual stream) size per position
  * attention     attention weights of one layer (all heads), fetched on demand
  * neurons       MLP neuron activations (the input of each block's MLP output projection,
                  i.e. the values right after the activation function / gating), summarised
                  per layer and token, with a token x neuron heatmap on demand
"""

from __future__ import annotations

import re
import threading
import uuid

MAX_TOKENS = 96
TOP_K = 5
_results: dict = {}          # analysis id -> attention tensors (latest few kept)
_lock = threading.Lock()


class AnalysisError(ValueError):
    pass


def _tok_text(tok, i: int) -> str:
    t = tok.decode([i], clean_up_tokenization_spaces=False)
    return t if t else tok.convert_ids_to_tokens(i)


def tokenize(spec: str, text: str, chat: bool = False) -> dict:
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(spec)
    text = text or ""
    if len(text) > 20000:
        raise AnalysisError("text is longer than 20,000 characters")
    if chat and getattr(tok, "chat_template", None):
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    else:
        ids = tok(text, add_special_tokens=True)["input_ids"]
    special = set(tok.all_special_ids)
    return {"tokens": [{"id": int(i), "text": _tok_text(tok, int(i)), "special": int(i) in special} for i in ids],
            "count": len(ids), "vocab_size": len(tok), "chars": len(text),
            "tokenizer": type(tok).__name__}


def _final_norm(sm):
    """The norm applied before the LM head (needed for the logit lens on intermediate layers)."""
    from model_viz.architecture.structure import final_norm
    try:
        return final_norm(sm.model, sm.blocks_path)
    except Exception:
        return None


def _mlp_out_modules(sm) -> list:
    """Per block: (module, its weight's parameter name) of the MLP output projection, or (None, None).
    Found by shape: the projection back to the hidden size with the widest input, outside attention."""
    from model_viz.architecture.hf_arch import family_prefix, kind_from_class
    from model_viz.architecture.structure import hidden_size, mlp_out
    hidden = hidden_size(sm.model)
    prefix = family_prefix({type(m).__name__ for m in sm.model.modules()
                            if type(m).__module__.startswith(type(sm.model).__module__.rsplit(".", 1)[0])})
    is_attn = lambda cls: kind_from_class(cls, prefix) == "attention"      # noqa: E731
    out = []
    for i, block in enumerate(sm.blocks):
        hit = mlp_out(block, hidden, is_attn) if hidden else None
        out.append((hit[1], f"{sm.blocks_path}.{i}.{hit[0]}.weight") if hit else (None, None))
    return out


def _input_dim(sm, param):
    """The weight dimension that the module's input runs along (from the module type, via describe())."""
    if not param or param not in sm.params:
        return None
    return next((d["dim"] for d in sm.describe(param)["dims"] if d["meaning"] == "input feature"), None)


def _moe_config(model):
    cfg = getattr(model.config, "text_config", None) or model.config
    n = next((getattr(cfg, k) for k in ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts")
              if isinstance(getattr(cfg, k, None), int) and getattr(cfg, k) > 1), None)
    k = next((getattr(cfg, k) for k in ("num_experts_per_tok", "moe_topk", "top_k", "experts_per_token")
              if isinstance(getattr(cfg, k, None), int) and getattr(cfg, k) > 0), None)
    return n, k


def _routers(sm):
    """Per block: (router module, its [experts, hidden] weight, bias, fused expert parameter names) or None.
    Found by shape: the module that owns a [num_experts, hidden] weight (not the experts themselves)."""
    from model_viz.architecture.structure import hidden_size
    n_exp, _ = _moe_config(sm.model)
    if not n_exp:
        return None
    hidden = hidden_size(sm.model)
    out = []
    for i, block in enumerate(sm.blocks):
        hit = None
        for name, m in block.named_modules():
            w = getattr(m, "weight", None)
            if isinstance(w, torch_nn_param()) and w.ndim == 2 and tuple(w.shape) == (n_exp, hidden):
                hit = (name, m, w, getattr(m, "bias", None) if isinstance(getattr(m, "bias", None), torch_nn_param()) else None)
                break
        if hit is None:
            out.append(None)
            continue
        experts = [f"{sm.blocks_path}.{i}.{pn}" for pn, p in block.named_parameters() if p.ndim == 3 and p.shape[0] == n_exp]
        out.append((hit[1], hit[2], hit[3], experts))
    return out if any(out) else None


def torch_nn_param():
    import torch
    return torch.nn.Parameter


def _neuron_summary(a, top_k: int = 6) -> dict:
    """a: [T, F] activations of one layer."""
    import torch
    absa = a.abs()
    amax = float(absa.max()) or 1.0
    flat = a.flatten()
    sample = flat if flat.numel() <= 200_000 else flat[torch.randint(0, flat.numel(), (200_000,))]
    lo, hi = (float(x) for x in torch.quantile(sample.float(), torch.tensor([0.005, 0.995])))
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    counts = torch.histc(flat.clamp(lo, hi), bins=40, min=lo, max=hi)
    tv, ti = absa.topk(min(top_k, a.shape[1]), dim=-1)
    return {
        "mean_abs": [round(float(v), 4) for v in absa.mean(-1)],
        "near_zero": [round(float(v), 4) for v in (absa < 0.01 * amax).float().mean(-1)],
        "hist": {"counts": [int(c) for c in counts], "lo": lo, "hi": hi},
        "top": [[[int(i), round(float(a[t, i]), 4)] for i in ti[t].tolist()] for t in range(a.shape[0])],
    }


def analyze(sm, prompt: str, chat: bool = True) -> dict:
    """sm: a steering.SteeringModel (weights already loaded)."""
    import torch

    prompt = (prompt or "").strip()
    if not prompt:
        raise AnalysisError("enter a prompt")
    model, tok = sm.model, sm.tok
    enc = sm._prompt_ids(prompt, chat)
    ids = enc["input_ids"]
    if ids.shape[1] > MAX_TOKENS:
        raise AnalysisError(f"the prompt is {ids.shape[1]} tokens; the analysis is limited to {MAX_TOKENS}")
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise AnalysisError("this model has no LM head, so there's nothing to read the layers with")
    norm = _final_norm(sm)

    captured, hooks = {}, []
    routers = _routers(sm)
    route_in: dict = {}
    for li, rt in enumerate(routers or []):
        if rt is not None:
            def grab(m, args, kwargs, li=li):
                x = args[0] if args else next((v for v in kwargs.values() if hasattr(v, "shape")), None)
                if x is not None:
                    route_in[li] = x.detach().float().reshape(-1, x.shape[-1]).cpu()
            hooks.append(rt[0].register_forward_pre_hook(grab, with_kwargs=True))
    mlp_mods = _mlp_out_modules(sm)
    for li, (mod, _) in enumerate(mlp_mods):
        if mod is not None:
            hooks.append(mod.register_forward_pre_hook(
                lambda m, args, li=li: captured.__setitem__(li, args[0][0].detach().float().cpu())))

    with sm.lock, torch.no_grad():
        prev = getattr(model.config, "_attn_implementation", None)
        try:   # attention weights need the eager implementation
            if prev != "eager" and hasattr(model, "set_attn_implementation"):
                model.set_attn_implementation("eager")
            out = model(**enc, output_hidden_states=True, output_attentions=True)
        finally:
            for h in hooks:
                h.remove()
            if prev and prev != "eager" and hasattr(model, "set_attn_implementation"):
                model.set_attn_implementation(prev)
        hs = out.hidden_states                     # embeddings + one per block (last one already normed in most HF models)
        final_logits = out.logits[0].float()
        final_top = final_logits.argmax(-1)        # the model's actual prediction at each position
        layers = []
        for li, h in enumerate(hs):
            h0 = h[0]
            last = li == len(hs) - 1
            x = h0 if (last or norm is None) else norm(h0.unsqueeze(0))[0]
            logits = final_logits if last else lm_head(x).float()
            probs = torch.softmax(logits, -1)
            top_p, top_i = probs.topk(TOP_K, -1)
            p_final = probs.gather(-1, final_top.unsqueeze(-1)).squeeze(-1)
            rank_final = (probs > p_final.unsqueeze(-1)).sum(-1)
            layers.append({
                "layer": "embeddings" if li == 0 else ("output" if last else li - 1),
                "norm": [round(float(v), 3) for v in h0.float().norm(dim=-1)],
                "top": [[[_tok_text(tok, int(i)), round(float(p), 4)] for i, p in zip(ti, tp)]
                        for ti, tp in zip(top_i.tolist(), top_p.tolist())],
                "p_final": [round(float(v), 4) for v in p_final],
                "rank_final": [int(v) for v in rank_final],
            })
        atts = [a[0].float().cpu().half() for a in (out.attentions or ()) if a is not None]

    neurons = [captured.get(i) for i in range(len(sm.blocks))]
    aid = uuid.uuid4().hex[:10]
    with _lock:
        route_summary, route_probs = _routing_summary(sm, routers, route_in, ids.shape[1])
        _results[aid] = {"att": atts, "mlp": [n.half() if n is not None else None for n in neurons], "route": route_probs}
        while len(_results) > 4:
            _results.pop(next(iter(_results)))
    toks = [{"id": int(i), "text": _tok_text(tok, int(i))} for i in ids[0].tolist()]
    return {"id": aid, "tokens": toks, "layers": layers,
            "prediction": [_tok_text(tok, int(i)) for i in final_top.tolist()],
            "has_attention": bool(atts), "num_attention_layers": len(atts),
            "num_heads": int(atts[0].shape[0]) if atts else 0,
            "norm_note": None if norm is not None else "No final norm found: intermediate layers are read without it.",
            "neurons": [{**_neuron_summary(n), "param": mlp_mods[i][1], "dim": _input_dim(sm, mlp_mods[i][1])}
                        if n is not None else None for i, n in enumerate(neurons)],
            "neuron_count": int(next((n.shape[1] for n in neurons if n is not None), 0)),
            "activation": sm.model.config.to_dict().get("hidden_act") or sm.model.config.to_dict().get("hidden_activation")
                          or sm.model.config.to_dict().get("activation_function"),
            "routing": route_summary,
            "edits_active": sum(1 for e in sm.edits if e["enabled"])}


def attention(aid: str, layer: int) -> dict:
    with _lock:
        res = _results.get(aid)
    if res is None:
        raise AnalysisError("analysis expired: run it again")
    atts = res["att"]
    if not atts:
        raise AnalysisError("this model doesn't expose attention weights (e.g. state-space models)")
    if not 0 <= layer < len(atts):
        raise AnalysisError(f"layer must be 0–{len(atts) - 1}")
    a = atts[layer]                                # [heads, T, T]
    return {"layer": layer, "heads": int(a.shape[0]), "size": int(a.shape[-1]),
            "weights": [[[round(float(v), 4) for v in row] for row in head] for head in a.float().tolist()]}


def neurons(aid: str, layer: int, buckets: int = 192) -> dict:
    """Token x neuron heatmap of one layer: |activation|, max over groups of neurons."""
    import torch
    with _lock:
        res = _results.get(aid)
    if res is None:
        raise AnalysisError("analysis expired: run it again")
    mlp = res["mlp"]
    if not 0 <= layer < len(mlp) or mlp[layer] is None:
        raise AnalysisError("no MLP neurons captured for that layer")
    a = mlp[layer].float().abs()                          # [T, F]
    T, F = a.shape
    step = max(1, -(-F // buckets))
    pad = step * -(-F // step) - F
    if pad:
        a = torch.cat([a, torch.zeros(T, pad)], dim=1)
    cells = a.view(T, -1, step).amax(-1)
    return {"layer": layer, "tokens": T, "neurons": F, "step": step, "cols": int(cells.shape[1]),
            "values": [[round(float(v), 4) for v in row] for row in cells]}


def _routing_summary(sm, routers, route_in, T):
    """Which experts the router picks for each token: top-k per token per layer + expert load.
    Router logits are recomputed from the router's input and weight (x·Wᵀ + b), so it works whatever the
    router module returns. Weights shown are softmax probabilities over all experts."""
    import torch
    if not routers or not route_in:
        return None, None
    n_exp, k = _moe_config(sm.model)
    k = min(k or 2, n_exp)
    layers, probs_all = [], []
    for li, rt in enumerate(routers):
        x = route_in.get(li)
        if rt is None or x is None:
            layers.append(None)
            probs_all.append(None)
            continue
        _, w, b, experts = rt
        logits = x[-T:] @ w.detach().float().cpu().t()
        if b is not None:
            logits = logits + b.detach().float().cpu()
        p = torch.softmax(logits, -1)
        tv, ti = p.topk(k, -1)
        load = torch.bincount(ti.flatten(), minlength=n_exp)
        layers.append({"layer": li, "top": [[[int(e), round(float(v), 4)] for e, v in zip(ti[t].tolist(), tv[t].tolist())] for t in range(T)],
                       "load": [int(c) for c in load], "expert_params": experts})
        probs_all.append(p.half())
    return {"num_experts": n_exp, "top_k": k, "layers": layers}, probs_all


def routing(aid: str, layer: int) -> dict:
    """Router probabilities of one layer: tokens x experts."""
    with _lock:
        res = _results.get(aid)
    if res is None:
        raise AnalysisError("analysis expired: run it again")
    probs = res.get("route")
    if not probs or not 0 <= layer < len(probs) or probs[layer] is None:
        raise AnalysisError("no routing captured for that layer")
    p = probs[layer].float()
    return {"layer": layer, "experts": int(p.shape[1]), "probs": [[round(float(v), 4) for v in row] for row in p]}
