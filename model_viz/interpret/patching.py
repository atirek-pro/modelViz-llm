"""Activation patching and causal tracing: which layers, sub-layers and heads carry a behaviour.

Two runs of the loaded model:
  clean      the prompt that produces the behaviour ("The Eiffel Tower is in" -> " Paris")
  corrupted  either a second prompt of the same length that changes the answer ("The Colosseum is in"),
             or (causal tracing, Meng et al. 2022) the clean prompt with Gaussian noise added to the
             embeddings of a subject phrase.
Then the corrupted run is repeated while one piece of the clean run's activations is copied in, and we
measure how much of the clean behaviour comes back:

  score = (metric_patched - metric_corrupted) / (metric_clean - metric_corrupted)      1 = fully restored

metric = logit(answer) - logit(wrong answer) at the last position, or P(answer) without a wrong answer.

Granularities
  residual   output of block L at token t                          -> layers x tokens
  sublayers  output of the attention / MLP sub-module of block L     -> layers x tokens, twice
  heads      one attention head's output (input slice of the attention output projection), all tokens
                                                                     -> layers x heads
Sub-modules are found from the model's structure (module classes and shapes), not layer names. All
patches of one layer run as a single batched forward pass.
"""

from __future__ import annotations

import time

MAX_TOKENS = 64
MAX_BATCH = 16


class PatchError(ValueError):
    pass


def _first(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def _with_first(o, new):
    if isinstance(o, tuple):
        return (new,) + tuple(o[1:])
    if isinstance(o, list):
        return [new] + list(o[1:])
    return new


def _sublayers(sm):
    """Per block: (attention sub-module, MLP sub-module, attention output projection) or Nones."""
    import torch.nn as nn

    from model_viz.architecture.hf_arch import family_prefix, kind_from_class
    from model_viz.architecture.structure import _io, hidden_size, mlp_out
    model = sm.model
    hidden = hidden_size(model)
    pre = family_prefix({type(m).__name__ for m in model.modules()
                         if type(m).__module__.startswith(type(model).__module__.rsplit(".", 1)[0])})
    kind = lambda m: kind_from_class(type(m).__name__, pre)          # noqa: E731
    cfg = getattr(model.config, "text_config", None) or model.config
    nh = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None)
    out = []
    for block in sm.blocks:
        children = dict(block.named_children())
        attn = next((m for m in children.values() if kind(m) == "attention"), None)
        hit = mlp_out(block, hidden, lambda c: kind_from_class(c, pre) == "attention")
        mlp = children.get(hit[0].split(".")[0]) if hit else None
        if mlp is None:
            mlp = next((m for m in children.values() if kind(m) == "mlp"), None)
        o_proj = None
        if attn is not None:
            # the projection back to the hidden size whose input is all heads side by side
            for _, m in attn.named_modules():
                io = _io(m) if isinstance(m, nn.Module) else None
                if io and io[1] == hidden and nh and io[0] % nh == 0:
                    o_proj = m
        out.append((attn, mlp, o_proj))
    return out, nh


def _answer_id(tok, prompt_ids, answer: str) -> int:
    """First token of `answer` as a continuation of the prompt."""
    a = answer if answer.startswith(" ") or not answer else " " + answer
    for cand in (a, answer):
        ids = tok(cand, add_special_tokens=False)["input_ids"]
        if ids:
            return ids[0]
    raise PatchError(f"can't tokenize the answer {answer!r}")


def _subject_positions(tok, ids, subject: str) -> list[int]:
    """Token positions of `subject` inside the prompt ids."""
    toks = [tok.decode([i]) for i in ids]
    text, spans = "", []
    for t in toks:
        spans.append((len(text), len(text) + len(t)))
        text += t
    at = text.find(subject)
    if at < 0:
        raise PatchError(f"the subject {subject!r} isn't in the prompt")
    end = at + len(subject)
    return [i for i, (a, b) in enumerate(spans) if a < end and b > at]


def run(sm, clean: str, answer: str, corrupted: str | None = None, wrong: str | None = None,
        subject: str | None = None, mode: str = "residual", chat: bool = False, noise: float = 3.0) -> dict:
    """sm: a loaded steering.SteeringModel."""
    import torch

    if mode not in ("residual", "sublayers", "heads"):
        raise PatchError("mode must be residual, sublayers or heads")
    if not answer:
        raise PatchError("enter the answer the clean prompt should produce")
    if not corrupted and not subject:
        raise PatchError("give a corrupted prompt, or a subject phrase to corrupt with noise (causal tracing)")
    t0 = time.time()
    model, tok, blocks = sm.model, sm.tok, sm.blocks
    dev = next(model.parameters()).device
    enc_c = sm._prompt_ids(clean, chat)
    ids_c = enc_c["input_ids"].to(dev)
    T = ids_c.shape[1]
    if T > MAX_TOKENS:
        raise PatchError(f"the prompt is {T} tokens; patching is limited to {MAX_TOKENS}")
    if corrupted:
        ids_x = sm._prompt_ids(corrupted, chat)["input_ids"].to(dev)
        if ids_x.shape[1] != T:
            raise PatchError(f"the two prompts must have the same number of tokens to compare positions "
                             f"(clean {T}, corrupted {ids_x.shape[1]}); change words for words of the same length in tokens")
        noise_pos = []
    else:
        ids_x = ids_c
        noise_pos = _subject_positions(tok, ids_c[0].tolist(), subject)
    a_id = _answer_id(tok, ids_c, answer)
    w_id = _answer_id(tok, ids_c, wrong) if wrong else None

    def metric(logits):                        # logits [B, T, V] -> [B]
        last = logits[:, -1].float()
        if w_id is not None:
            return last[:, a_id] - last[:, w_id]
        return torch.softmax(last, -1)[:, a_id]

    emb = model.get_input_embeddings()
    g = torch.Generator(device="cpu").manual_seed(0)
    noise_vec = None
    if noise_pos:
        std = float(emb.weight.float().std())
        noise_vec = (torch.randn((len(noise_pos), emb.weight.shape[1]), generator=g) * noise * std)

    def noise_hook(mod, args, out):
        if noise_vec is None:
            return out
        out = out.clone()
        out[:, noise_pos] = out[:, noise_pos] + noise_vec.to(out.device, out.dtype)
        return out

    subs, nh = _sublayers(sm)
    if mode == "sublayers" and any(a is None or m is None for a, m, _ in subs):
        raise PatchError("couldn't find an attention and an MLP sub-module in every block of this model")
    if mode == "heads" and (not nh or any(o is None for _, _, o in subs)):
        raise PatchError("couldn't find the attention output projection (to split heads) in this model")

    hooks = []
    with sm.lock, torch.no_grad():
        try:
            # ---- clean run: record what we may patch in
            rec = {"resid": {}, "attn": {}, "mlp": {}, "heads": {}}

            def keep(store, i, first=True):
                def h(mod, args, out):
                    store[i] = (_first(out) if first else out).detach().clone()
                return h

            def keep_in(store, i):
                def h(mod, args):
                    store[i] = args[0].detach().clone()
                return h
            for i, b in enumerate(blocks):
                hooks.append(b.register_forward_hook(keep(rec["resid"], i)))
                a, m, o = subs[i]
                if mode == "sublayers":
                    hooks.append(a.register_forward_hook(keep(rec["attn"], i)))
                    hooks.append(m.register_forward_hook(keep(rec["mlp"], i)))
                if mode == "heads":
                    hooks.append(o.register_forward_pre_hook(keep_in(rec["heads"], i)))
            m_clean = float(metric(model(input_ids=ids_c).logits)[0])
            for h in hooks:
                h.remove()
            hooks.clear()

            # ---- corrupted baseline
            hooks.append(emb.register_forward_hook(noise_hook))
            m_corr = float(metric(model(input_ids=ids_x).logits)[0])
            if abs(m_clean - m_corr) < 1e-6:
                raise PatchError("the clean and corrupted runs give the same score for the answer, so there's nothing "
                                 "to restore; pick prompts where the answer changes")

            def batched(n_items, install):
                """Run the corrupted input as a batch of n_items, `install(handles, offset, size)` sets patch hooks."""
                scores = []
                for off in range(0, n_items, MAX_BATCH):
                    size = min(MAX_BATCH, n_items - off)
                    hs = install(off, size)
                    try:
                        scores += [float(v) for v in metric(model(input_ids=ids_x.expand(size, -1)).logits)]
                    finally:
                        for h in hs:
                            h.remove()
                return [(s - m_corr) / (m_clean - m_corr) for s in scores]

            def patch_out(module, clean_act, off, size, per_position=True):
                def h(mod, args, out):
                    x = _first(out).clone()
                    for k in range(size):
                        p = off + k
                        x[k, p] = clean_act[0, p].to(x.dtype)
                    return _with_first(out, x)
                return module.register_forward_hook(h)

            grids = {}
            L = len(blocks)
            if mode == "residual":
                grids["residual"] = [batched(T, lambda off, size, i=i: [patch_out(blocks[i], rec["resid"][i], off, size)])
                                     for i in range(L)]
            elif mode == "sublayers":
                grids["attention"] = [batched(T, lambda off, size, i=i: [patch_out(subs[i][0], rec["attn"][i], off, size)])
                                      for i in range(L)]
                grids["mlp"] = [batched(T, lambda off, size, i=i: [patch_out(subs[i][1], rec["mlp"][i], off, size)])
                                for i in range(L)]
            else:
                def patch_heads(i, off, size):
                    clean_in = rec["heads"][i]
                    hd = clean_in.shape[-1] // nh

                    def h(mod, args):
                        x = args[0].clone()
                        for k in range(size):
                            hh = off + k
                            x[k, :, hh * hd:(hh + 1) * hd] = clean_in[0, :, hh * hd:(hh + 1) * hd].to(x.dtype)
                        return (x,) + tuple(args[1:])
                    return [subs[i][2].register_forward_pre_hook(h)]
                grids["heads"] = [batched(nh, lambda off, size, i=i: patch_heads(i, off, size)) for i in range(L)]
        finally:
            for h in hooks:
                h.remove()

    def text(i):
        t = tok.decode([i], clean_up_tokenization_spaces=False)
        return t if t else tok.convert_ids_to_tokens(i)
    return {
        "mode": mode, "grids": grids, "num_layers": len(blocks), "num_heads": nh,
        "tokens": [text(int(i)) for i in ids_c[0].tolist()],
        "corrupted_tokens": [text(int(i)) for i in ids_x[0].tolist()] if corrupted else None,
        "noised_positions": noise_pos,
        "metric": "logit difference" if w_id is not None else "probability",
        "answer": text(a_id), "wrong": text(w_id) if w_id is not None else None,
        "clean": m_clean, "corrupted": m_corr, "seconds": round(time.time() - t0, 2),
        "edits_active": sum(1 for e in sm.edits if e["enabled"]),
    }
