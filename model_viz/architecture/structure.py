"""Find the parts of a model that steering / analysis need, from its structure, not layer names.

  find_blocks(model)     the stack of transformer blocks the residual stream runs through
  final_norm(model, …)   the norm applied after the last block (needed for the logit lens)
  mlp_out(block, …)      the MLP's output projection: its INPUT is "the neurons"

Everything is decided from module types, tensor shapes and the model's own config (layer count,
hidden size), so models with unfamiliar layer names work the same way.
"""

from __future__ import annotations


def _text_cfg(model):
    cfg = getattr(model, "config", None)          # timm / plain PyTorch models have no transformers config
    if cfg is None:
        return object()
    return getattr(cfg, "text_config", None) or getattr(cfg, "get_text_config", lambda: cfg)() or cfg


def hidden_size(model) -> int | None:
    try:
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    except (NotImplementedError, AttributeError):
        emb = None
    w = getattr(emb, "weight", None)
    if w is not None and w.ndim == 2:
        return int(w.shape[1])
    cfg = _text_cfg(model)
    return getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None) or getattr(cfg, "d_model", None)


def _path_of(model, module) -> str | None:
    for name, m in model.named_modules():
        if m is module:
            return name
    return None


def find_blocks(model):
    """-> (path, ModuleList). The block stack that sits next to the model's input embedding,
    preferring the one whose length is the configured number of layers. (The largest list is not
    enough: MoE expert lists or a vision encoder can be longer than the text stack.)"""
    import torch
    lists = [(n, m) for n, m in model.named_modules()
             if isinstance(m, torch.nn.ModuleList) and len(m) and any(True for _ in m[0].parameters())]
    if not lists:
        raise ValueError("Could not find a stack of blocks (nn.ModuleList) in this model")
    # outermost lists only: an MoE's expert list lives inside a block
    lists = [(n, m) for n, m in lists if not any(n.startswith(o + ".") for o, _ in lists if o != n)]
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    emb_path = _path_of(model, emb) if emb is not None else None
    if emb_path is not None:
        parent = emb_path.rpartition(".")[0]
        near = [(n, m) for n, m in lists if not parent or n.startswith(parent + ".")]
        lists = near or lists
    n_layers = getattr(_text_cfg(model), "num_hidden_layers", None) or getattr(_text_cfg(model), "n_layer", None)
    exact = [(n, m) for n, m in lists if n_layers and len(m) == n_layers]
    pool = exact or lists
    # among equals, the one closest to the embedding (fewest path parts), then the longest
    return min(pool, key=lambda nm: (-len(nm[1]), nm[0].count(".")))


def _io(m):
    """(in_features, out_features) of a dense projection, from its type."""
    import torch
    if isinstance(m, torch.nn.Linear):
        return m.in_features, m.out_features
    if type(m).__name__ == "Conv1D" and getattr(m, "weight", None) is not None:   # transformers' GPT-2 layout [in, out]
        return int(m.weight.shape[0]), int(m.weight.shape[1])
    return None


def mlp_out(block, hidden: int, is_attention=lambda cls: False):
    """-> (name inside the block, module) of the MLP output projection, or None.
    It projects back to the hidden size from the widest input, and isn't inside attention."""
    best = None
    attn_prefixes = [n for n, m in block.named_modules() if n and is_attention(type(m).__name__)]
    for name, m in block.named_modules():
        io = _io(m)
        if not io or not name:
            continue
        fan_in, fan_out = io
        if fan_out != hidden or fan_in <= hidden:
            continue
        if any(name == a or name.startswith(a + ".") for a in attn_prefixes):
            continue
        if best is None or fan_in > best[2]:
            best = (name, m, fan_in)
    return (best[0], best[1]) if best else None


def final_norm(model, blocks_path: str):
    """The norm after the last block: among the block stack's siblings, a module whose parameters
    are all per-channel vectors of the hidden size (registered after the blocks, if several)."""
    hidden = hidden_size(model)
    parent_path = blocks_path.rpartition(".")[0]
    parent = model.get_submodule(parent_path) if parent_path else model
    blocks_name = blocks_path.rpartition(".")[2]
    after, cands = False, []
    for name, m in parent.named_children():
        if name == blocks_name:
            after = True
            continue
        ps = list(m.parameters(recurse=False)) if next(m.children(), None) is None else []
        if ps and all(p.ndim == 1 and (hidden is None or p.shape[0] == hidden) for p in ps):
            cands.append((after, name, m))
    if not cands:
        return None
    later = [c for c in cands if c[0]]
    return (later[0] if later else cands[-1])[2]
