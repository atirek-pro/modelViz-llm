"""Activation steering (contrastive activation addition).

1. Run "positive" and "negative" example texts through the model and record the
   residual-stream activations after every transformer block (mean over tokens).
2. steering vector[layer] = mean(positive) - mean(negative)
3. During generation, a forward hook adds the vector's *direction* to that block's
   output, scaled so  strength 1.0 = one typical activation norm at that layer.
   Positive strength pushes toward the positive concept, negative pushes away.
   Tested on Qwen2.5-0.5B-Instruct: |strength| 0.5-1.0 in the first third of the
   layers changes tone clearly; 2.0+ starts to break the text.

The first token is excluded when averaging: its activations are often hundreds
of times larger than the rest ("attention sink") and would swamp the difference.

Runs the real weights with PyTorch, on Apple-Silicon GPU (MPS) when available.
Works for Hugging Face-format models (hub repo or local folder with config.json).
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import re
import threading
import time
import uuid

MAX_TEXTS = 64
MAX_TEXT_CHARS = 2000
MAX_NEW_TOKENS = 200
# Size limits come from the hardware actually present (hardware.max_params).


class SteeringError(ValueError):
    pass


# The same edits for every parameter of every model. Nothing here depends on layer names:
# what a dimension means comes from PyTorch module types (see describe()), and index helpers
# (words, attention heads) appear when a dimension's SIZE matches the vocabulary / head layout.
EDIT_OPS = {
    "scale": {"scope": "tensor", "label": "Multiply the whole tensor by a factor", "args": [["factor", "number", 0.5]]},
    "add": {"scope": "tensor", "label": "Add a constant to every value", "args": [["value", "number", 0.01]]},
    "fill": {"scope": "tensor", "label": "Set every value to a constant", "args": [["value", "number", 0]]},
    "zero": {"scope": "tensor", "label": "Set the whole tensor to zero", "args": []},
    "noise": {"scope": "tensor", "label": "Add Gaussian noise (std relative to the tensor's own std)",
              "args": [["relative_std", "number", 0.1], ["seed", "number", 0]]},
    "clamp": {"scope": "tensor", "label": "Clip values into a range", "args": [["min", "number", -1], ["max", "number", 1]]},
    "slice_scale": {"scope": "slice", "label": "Multiply some slices (rows, columns, …) by a factor",
                    "args": [["dim", "dim", 0], ["index", "index", "0"], ["factor", "number", 0]]},
    "slice_zero": {"scope": "slice", "label": "Zero some slices", "args": [["dim", "dim", 0], ["index", "index", "0"]]},
    "slice_fill": {"scope": "slice", "label": "Set some slices to a constant",
                   "args": [["dim", "dim", 0], ["index", "index", "0"], ["value", "number", 0]]},
    "slice_noise": {"scope": "slice", "label": "Add noise to some slices",
                    "args": [["dim", "dim", 0], ["index", "index", "0"], ["relative_std", "number", 0.5]]},
    "slice_copy": {"scope": "slice", "label": "Copy one slice onto others",
                   "args": [["dim", "dim", 0], ["source", "index", "0"], ["index", "index", "1"]]},
    "slice_swap": {"scope": "slice", "label": "Swap two equal-sized sets of slices",
                   "args": [["dim", "dim", 0], ["a", "index", "0"], ["b", "index", "1"]]},
    "element": {"scope": "element", "label": "Set one value (position like 3,17)", "args": [["position", "text", "0"], ["value", "number", 0]]},
}
MAX_INDICES = 100_000


def parse_indices(spec, limit: int) -> list[int]:
    """'0, 3, 10-15' -> [0, 3, 10, ..., 15], each < limit."""
    out = []
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise SteeringError(f"bad index {part!r}: use e.g. 0,3,10-15")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if b < a or b >= limit:
            raise SteeringError(f"index range {part} is outside 0–{limit - 1}")
        out.extend(range(a, b + 1))
        if len(out) > MAX_INDICES:
            raise SteeringError(f"at most {MAX_INDICES} indices")
    if not out:
        raise SteeringError("give at least one index")
    return sorted(set(out))


def _device():
    from model_viz.core import hardware
    return hardware.device()


def _find_blocks(model):
    """The block stack the residual stream runs through (structure-based, see structure.py)."""
    from model_viz.architecture.structure import find_blocks
    try:
        return find_blocks(model)
    except ValueError as e:
        raise SteeringError(str(e)) from e


class SteeringModel:
    def __init__(self, spec: str, num_params: int, remote: tuple[str, str] | None = None):
        import torch
        import transformers

        from model_viz.core import hardware
        limit = hardware.max_params("inference")
        if num_params > limit:
            hw = hardware.info()
            raise SteeringError(f"{num_params / 1e9:.1f}B parameters is too large for this {hw['name']} "
                                f"({hw['memory_bytes'] / 2**30:.0f} GB; limit ~{limit / 1e9:.1f}B).")
        self.spec = spec
        self.device = _device()
        dtype = hardware.inference_dtype(num_params)
        from model_viz.core.downloads import DownloadCancelled, ensure_downloaded
        try:   # cancellable, resumable download into the Hugging Face cache (local folders are used as they are)
            path = ensure_downloaded(f"{spec}@{remote[1]}" if remote else spec, "Steering: loading weights",
                                     include_code=bool(remote))
        except DownloadCancelled as e:
            raise SteeringError(str(e)) from e
        extra = {"trust_remote_code": True} if remote else {}
        self.tok = transformers.AutoTokenizer.from_pretrained(path, **extra)
        model = None
        for auto in (transformers.AutoModelForCausalLM, getattr(transformers, "AutoModelForImageTextToText", None)):
            if auto is None:
                continue
            try:
                model = auto.from_pretrained(path, dtype=dtype, **extra)
                break
            except (ValueError, KeyError):
                continue
        if model is None:
            raise SteeringError("transformers can't load this model for text generation")
        self.model = model.to(self.device).eval()
        self.blocks_path, self.blocks = _find_blocks(self.model)
        self.dtype = str(dtype).removeprefix("torch.")
        self.vectors: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.params = dict(self.model.named_parameters(remove_duplicate=False))
        self.originals: dict = {}          # param name -> untouched copy (CPU, original dtype)
        self.edits: list[dict] = []
        self._changes: dict = {}           # param name -> relative change ||W - W0|| / ||W0||
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    @property
    def has_chat_template(self) -> bool:
        return bool(getattr(self.tok, "chat_template", None))

    def info(self) -> dict:
        return {
            "source": self.spec, "device": self.device, "dtype": self.dtype,
            "num_layers": len(self.blocks), "blocks_path": self.blocks_path,
            "chat_template": self.has_chat_template,
        }

    # ------------------------------------------------------------------
    def _block_activations(self, texts: list[str]):
        """Per text: [num_layers, H] mean activation after each block (first token excluded)."""
        import torch
        rows = []
        with torch.no_grad():
            for t in texts:
                enc = self.tok(t, return_tensors="pt").to(self.device)
                out = self.model(**enc, output_hidden_states=True)
                hs = out.hidden_states[1: len(self.blocks) + 1]      # [0] is the embedding output
                skip = 1 if enc["input_ids"].shape[1] > 1 else 0
                rows.append(torch.stack([h[0, skip:].float().mean(dim=0) for h in hs]))   # [L, H]
        return torch.stack(rows)                                     # [n, L, H]

    def compute_vector(self, positive: list[str], negative: list[str]) -> dict:
        import torch
        positive, negative = _clean(positive, "positive"), _clean(negative, "negative")
        with self.lock:
            P = self._block_activations(positive)
            N = self._block_activations(negative)
        diff = P.mean(0) - N.mean(0)                                 # [L, H]
        scale = torch.cat([P, N]).norm(dim=-1).mean(0)               # typical activation norm per layer
        rel = (diff.norm(dim=-1) / scale.clamp_min(1e-6)).tolist()
        vid = uuid.uuid4().hex[:12]
        self.vectors = {vid: {"diff": diff, "scale": scale,         # keep only the latest vector
                              "examples": {"positive": positive, "negative": negative}}}
        best = round(0.25 * (len(rel) - 1))   # early-middle layers steer most cleanly
        return {
            "id": vid,
            "layers": [{"layer": i, "relative_norm": r, "norm": float(diff[i].norm())} for i, r in enumerate(rel)],
            "suggested_layer": best,
            "n_positive": len(positive), "n_negative": len(negative),
        }

    # ------------------------------------------------------------------
    def _prompt_ids(self, prompt: str, chat: bool):
        if chat and self.has_chat_template:
            ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                               add_generation_prompt=True, return_tensors="pt", return_dict=True)
            return {k: v.to(self.device) for k, v in ids.items()}
        return self.tok(prompt, return_tensors="pt").to(self.device)

    def _generate(self, enc, max_new_tokens: int) -> str:
        import torch
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def generate(self, prompt: str, vector_id: str | None, layer, strength: float,
                 max_new_tokens: int = 60, chat: bool = True) -> dict:
        """Original model vs modified model (steering vector and/or weight edits)."""
        if not -4 <= float(strength) <= 4:
            raise SteeringError("Strength must be between -4 and 4")
        use_vec = bool(vector_id) and float(strength) != 0
        if use_vec and vector_id not in self.vectors:
            raise SteeringError("Steering vector expired: compute it again")
        active = [e for e in self.edits if e["enabled"]]
        if not use_vec and not active:
            raise SteeringError("Nothing to compare: compute a steering vector or apply a weight edit")
        # one layer (6) or several ("6-8", "4,6,8"): each layer gets its own concept direction
        layers = parse_indices(layer, len(self.blocks)) if use_vec else []
        if len(layers) > 16:
            raise SteeringError("steer at most 16 layers at once")
        prompt = (prompt or "").strip()
        if not prompt or len(prompt) > MAX_TEXT_CHARS:
            raise SteeringError(f"Prompt must be 1–{MAX_TEXT_CHARS} characters")
        max_new_tokens = max(1, min(int(max_new_tokens), MAX_NEW_TOKENS))
        handles = []

        def make_hook(vec):
            def hook(_module, _inputs, output):
                if isinstance(output, tuple):
                    return (output[0] + vec.to(output[0].dtype),) + output[1:]
                return output + vec.to(output.dtype)
            return hook

        with self.lock:
            enc = self._prompt_ids(prompt, chat)
            with self._original_weights():
                baseline = self._generate(enc, max_new_tokens)
            if use_vec:
                v = self.vectors[vector_id]
                for li in layers:
                    d = v["diff"][li] / v["diff"][li].norm().clamp_min(1e-6)
                    vec = (d * float(strength) * v["scale"][li]).to(self.device)
                    handles.append(self.blocks[li].register_forward_hook(make_hook(vec)))
            try:
                steered = self._generate(enc, max_new_tokens)
            finally:
                for h in handles:
                    h.remove()
        label = None
        if use_vec:
            label = str(layers[0]) if len(layers) == 1 else ",".join(map(str, layers))
        return {"baseline": baseline, "steered": steered, "layer": label,
                "strength": strength if use_vec else None, "edits": [e["summary"] for e in active]}

    # ------------------------------------------------------------------
    # Weight editing (live, in memory; always rebuilt from the untouched original)
    # ------------------------------------------------------------------
    def resolve(self, name: str) -> str:
        """Checkpoint / tree tensor name -> this model's parameter name."""
        if name in self.params:
            return name
        for cand in (f"model.{name}", f"transformer.{name}", name.removeprefix("model."), name.removeprefix("transformer.")):
            if cand in self.params:
                return cand
        hits = [p for p in self.params if p.endswith("." + name) or name.endswith("." + p)]
        if len(hits) == 1:
            return hits[0]
        raise SteeringError(f"no parameter {name!r} in the loaded model")

    # --- describing parameters (structure, not names) -------------------------------------
    def _heads(self):
        cfg = getattr(self.model.config, "text_config", None) or self.model.config
        nh = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None)
        hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None) or getattr(cfg, "d_model", None)
        hd = getattr(cfg, "head_dim", None) or (hidden // nh if hidden and nh else None)
        nkv = getattr(cfg, "num_key_value_heads", None) or nh
        return hd, nh, nkv

    def describe(self, name: str) -> dict:
        """What each dimension of a parameter means, from the module type that owns it."""
        import torch.nn as nn
        p = self.params[name]
        shape = list(p.shape)
        mod_name, _, local = name.rpartition(".")
        try:
            mod = self.model.get_submodule(mod_name) if mod_name else self.model
        except AttributeError:
            mod = None
        cls = type(mod).__name__ if mod is not None else "?"
        vocab = {len(self.tok)} | ({self.model.config.vocab_size} if getattr(self.model.config, "vocab_size", None) else set())
        hd, nh, nkv = self._heads()
        tcfg = getattr(self.model.config, "text_config", None) or self.model.config
        dims = []
        for d, size in enumerate(shape):
            meaning = None
            if local == "weight" and d < 2:
                if isinstance(mod, nn.Embedding):
                    meaning = ("row per index (token id)", "embedding feature")[d]
                elif isinstance(mod, nn.Linear):
                    meaning = ("output feature", "input feature")[d]
                elif cls == "Conv1D":                       # transformers' Conv1D stores [in, out]
                    meaning = ("input feature", "output feature")[d]
                elif isinstance(mod, nn.modules.conv._ConvNd):
                    meaning = ("output channel", "input channel")[d]
            if meaning is None and p.ndim == 1:
                meaning = "channel"
            info = {"dim": d, "size": size, "meaning": meaning or f"dim {d}"}
            if size in vocab:
                info["words"] = True
            # fused MoE expert weights ([experts, …]): the dimension the size of the expert count
            n_exp = next((getattr(tcfg, k, None) for k in ("num_local_experts", "num_experts", "n_routed_experts")
                          if isinstance(getattr(tcfg, k, None), int)), None)
            if p.ndim == 3 and n_exp and size == n_exp and info["meaning"].startswith("dim"):
                info["meaning"] = "expert"
            # size-based helper: a dimension whose size is a whole number of attention-head widths
            # (query heads, key/value heads, or a fused q+k+v / k+v projection) can be indexed by head
            if hd and nh:
                for count, label in ((nh, "query-head blocks"), (nkv, "key/value-head blocks"),
                                     (nh + 2 * nkv, "q+k+v head blocks"), (2 * nkv, "k+v head blocks")):
                    if count * hd == size:
                        info["heads"] = {"count": count, "size": hd, "label": label}
                        break
            dims.append(info)
        return {"param": name, "module": mod_name, "module_class": cls, "local": local, "shape": shape,
                "numel": p.numel(), "dims": dims, "tied_with": self._tied(name)}

    def targets(self) -> dict:
        mods = [n for n, m in self.model.named_modules() if n and next(m.parameters(), None) is not None]
        return {"params": list(self.params), "modules": mods}

    def target_info(self, target: str) -> dict:
        target = target.strip()
        if target in self.params or self._try_resolve(target):
            return {"kind": "param", **self.describe(self.resolve(target))}
        try:
            mod = self.model.get_submodule(target)
        except AttributeError:
            raise SteeringError(f"no parameter or module named {target!r} in the loaded model")
        names = [f"{target}.{n}" for n, _ in mod.named_parameters()]
        if not names:
            raise SteeringError(f"{target} has no parameters")
        return {"kind": "module", "module": target, "module_class": type(mod).__name__,
                "params": [self.describe(n) for n in names[:300]], "count": len(names)}

    def _try_resolve(self, name):
        try:
            self.resolve(name)
            return True
        except SteeringError:
            return False

    # --- index helpers ---------------------------------------------------------------------
    def _words(self, part: str) -> list[int]:
        found = []
        for variant in (part, " " + part):
            enc = self.tok(variant, add_special_tokens=False)["input_ids"]
            if len(enc) == 1:
                found.append(enc[0])
        if not found:
            pieces = self.tok.convert_ids_to_tokens(self.tok(part, add_special_tokens=False)["input_ids"])
            raise SteeringError(f"'{part}' is several tokens ({' | '.join(pieces)}); use a single-token word or #id")
        return found

    def _index(self, spec, dim: dict) -> list[int]:
        """'0,3,10-15'  ·  'h2' / 'h0-3' (dims that split into heads)  ·  'cat, #42' (dims the size of the vocabulary)."""
        out = []
        for part in [p.strip() for p in str(spec).split(",") if p.strip()]:
            if re.fullmatch(r"\d+(-\d+)?", part):
                out += parse_indices(part, dim["size"])
            elif m := re.fullmatch(r"h(\d+)(?:-(\d+))?", part, re.I):
                if "heads" not in dim:
                    raise SteeringError(f"dim {dim['dim']} ({dim['size']}) doesn't split into attention heads")
                h = dim["heads"]
                lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
                if hi >= h["count"]:
                    raise SteeringError(f"there are {h['count']} {h['label']} (h0–h{h['count'] - 1})")
                for k in range(lo, hi + 1):
                    out += list(range(k * h["size"], (k + 1) * h["size"]))
            elif re.fullmatch(r"#\d+", part):
                out.append(int(part[1:]))
            else:
                if not dim.get("words"):
                    raise SteeringError(f"'{part}': words only work on a dimension the size of the vocabulary")
                out += self._words(part)
        out = sorted(set(out))
        if not out:
            raise SteeringError("enter at least one index")
        if out[-1] >= dim["size"]:
            raise SteeringError(f"index {out[-1]} is outside dim {dim['dim']} (size {dim['size']})")
        if len(out) > MAX_INDICES:
            raise SteeringError(f"at most {MAX_INDICES} indices")
        return out

    # --- applying an edit to one tensor ----------------------------------------------------
    def _apply_op(self, w, name: str, op: str, args: dict):
        import torch
        if op not in EDIT_OPS:
            raise SteeringError(f"unknown edit {op!r}")
        info = self.describe(name)
        num = lambda k, d: float(args.get(k, d))                       # noqa: E731
        if op == "scale":
            return w * num("factor", 1), f"× {num('factor', 1):g}"
        if op == "add":
            return w + num("value", 0), f"+ {num('value', 0):g}"
        if op == "fill":
            return torch.full_like(w, num("value", 0)), f"= {num('value', 0):g}"
        if op == "zero":
            return torch.zeros_like(w), "set to 0"
        if op == "noise":
            r = num("relative_std", 0.1)
            g = torch.Generator().manual_seed(int(num("seed", 0)))
            return w + torch.randn(w.shape, generator=g) * (r * float(w.std() if w.numel() > 1 else 1)), f"+ noise {r:g}·std"
        if op == "clamp":
            lo, hi = num("min", -1), num("max", 1)
            if lo > hi:
                raise SteeringError("min must be ≤ max")
            return w.clamp(lo, hi), f"clamped to [{lo:g}, {hi:g}]"
        if op == "element":
            pos = [int(x) for x in re.findall(r"-?\d+", str(args.get("position", "")))]
            if len(pos) != w.ndim or any(not 0 <= q < n for q, n in zip(pos, w.shape)):
                raise SteeringError(f"position needs {w.ndim} number(s) within shape {list(w.shape)}")
            w = w.clone()
            w[tuple(pos)] = num("value", 0)
            return w, f"[{','.join(map(str, pos))}] = {num('value', 0):g}"
        # slice ops
        d = int(args.get("dim", 0))
        if not 0 <= d < w.ndim:
            raise SteeringError(f"dim must be 0–{w.ndim - 1}")
        dim = info["dims"][d]
        what = f"{dim['meaning']} (dim {d})"
        w = w.clone()
        if op == "slice_swap":
            a, b = self._index(args.get("a", ""), dim), self._index(args.get("b", ""), dim)
            if len(a) != len(b):
                raise SteeringError("both sides must select the same number of slices")
            ta, tb = torch.tensor(a), torch.tensor(b)
            va, vb = w.index_select(d, ta).clone(), w.index_select(d, tb).clone()
            w.index_copy_(d, ta, vb)
            w.index_copy_(d, tb, va)
            return w, f"swap {what} [{args.get('a')}] ↔ [{args.get('b')}]"
        idx = self._index(args.get("index", ""), dim)
        ti = torch.tensor(idx)
        if op == "slice_copy":
            src = self._index(args.get("source", ""), dim)[0]
            row = w.index_select(d, torch.tensor([src])).clone()
            w.index_copy_(d, ti, row.expand(*[len(idx) if k == d else n for k, n in enumerate(w.shape)]).contiguous())
            return w, f"{what} [{args.get('index')}] ← copy of [{args.get('source')}]"
        cur = w.index_select(d, ti)
        if op == "slice_scale":
            new, lab = cur * num("factor", 0), f"× {num('factor', 0):g}"
        elif op == "slice_zero":
            new, lab = torch.zeros_like(cur), "zeroed"
        elif op == "slice_fill":
            new, lab = torch.full_like(cur, num("value", 0)), f"= {num('value', 0):g}"
        else:   # slice_noise
            r = num("relative_std", 0.5)
            g = torch.Generator().manual_seed(0)
            new, lab = cur + torch.randn(cur.shape, generator=g) * (r * float(w.std())), f"+ noise {r:g}·std"
        w.index_copy_(d, ti, new)
        return w, f"{what} [{args.get('index')}] {lab}"

    def _rebuild(self, name: str):
        """Recompute a parameter from its original + every enabled edit that touches it, in order."""
        import torch
        orig = self.originals[name]
        w = orig.float().clone()
        for e in self.edits:
            if name in e["params"] and e["enabled"]:
                w, _ = self._apply_op(w, name, e["op"], e["args"])
        p = self.params[name]
        with torch.no_grad():
            p.data.copy_(w.to(p.dtype).to(p.device))
        rel = float((w - orig.float()).norm() / orig.float().norm().clamp_min(1e-12))
        self._changes[name] = rel
        for e in self.edits:
            if name in e["params"]:
                e["tensor_change"] = max(self._changes.get(n, 0.0) for n in e["params"])

    def _tied(self, name: str) -> list[str]:
        p = self.params[name]
        return [n for n, q in self.params.items() if n != name and q.data_ptr() == p.data_ptr()]

    def add_edit(self, target: str, op: str, args: dict) -> dict:
        """target = one parameter, or a module (the edit then applies to all its parameters)."""
        with self.lock:
            if op not in EDIT_OPS:
                raise SteeringError(f"unknown edit {op!r}; choose one of {', '.join(EDIT_OPS)}")
            info = self.target_info(target)
            if info["kind"] == "module":
                if EDIT_OPS[op]["scope"] != "tensor":
                    raise SteeringError("slice / element edits need one parameter (pick it in the list); "
                                        "a whole module only takes whole-tensor edits")
                seen, params = set(), []
                for pinfo in info["params"]:
                    ptr = self.params[pinfo["param"]].data_ptr()
                    if ptr not in seen:                 # tied parameters only once
                        seen.add(ptr)
                        params.append(pinfo["param"])
                where = f"{info['module']} ({len(params)} parameters)"
            else:
                params = [info["param"]]
                where = info["param"]
            labels = []
            for name in params:
                if name not in self.originals:
                    self.originals[name] = self.params[name].detach().to("cpu").clone()
                _, label = self._apply_op(self.originals[name].float(), name, op, args or {})   # validate first
                labels.append(label)
            tied = sorted({t for n in params for t in self._tied(n)} - set(params))
            e = {"id": uuid.uuid4().hex[:8], "target": target, "params": params, "param": params[0], "op": op,
                 "args": args or {}, "enabled": True, "summary": f"{where}: {labels[0]}", "tied_with": tied}
            self.edits.append(e)
            for name in params:
                self._rebuild(name)
            self._persist_edits()
            return e

    def set_edit(self, eid: str, enabled: bool | None = None, remove: bool = False) -> list[dict]:
        with self.lock:
            e = next((x for x in self.edits if x["id"] == eid), None)
            if e is None:
                raise SteeringError("no such edit")
            if remove:
                self.edits.remove(e)
            elif enabled is not None:
                e["enabled"] = bool(enabled)
            for name in e["params"]:
                self._rebuild(name)
            self._persist_edits()
            return self.edits

    def reset_edits(self):
        import torch
        with self.lock:
            with torch.no_grad():
                for name, orig in self.originals.items():
                    p = self.params[name]
                    p.data.copy_(orig.to(p.dtype).to(p.device))
            self.edits, self.originals, self._changes = [], {}, {}
            self._persist_edits()

    @contextlib.contextmanager
    def _original_weights(self):
        """Temporarily put the untouched weights back (for the 'original' side of a comparison)."""
        import torch
        touched = {n for e in self.edits if e["enabled"] for n in e["params"]}
        saved = {}
        with torch.no_grad():
            for name in touched:
                p = self.params[name]
                saved[name] = p.data.clone()
                p.data.copy_(self.originals[name].to(p.dtype).to(p.device))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, data in saved.items():
                    self.params[name].data.copy_(data)

    # ------------------------------------------------------------------
    # Persistence (external SSD): steering vectors and the current edit list
    # ------------------------------------------------------------------
    def _store(self, kind: str) -> "Path":
        from model_viz.core.storage import MODELS_ROOT
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", self.spec.strip("/"))[-80:]
        d = MODELS_ROOT / "steering" / kind / safe
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_vector(self, vector_id: str, name: str) -> dict:
        from safetensors.torch import save_file
        if vector_id not in self.vectors:
            raise SteeringError("compute a steering vector first")
        safe = re.sub(r"[^A-Za-z0-9_-]+", "-", name or "vector").strip("-")[:50] or "vector"
        v = self.vectors[vector_id]
        path = self._store("vectors") / f"{safe}.safetensors"
        save_file({"diff": v["diff"].float().cpu().contiguous(), "scale": v["scale"].float().cpu().contiguous()}, str(path),
                  metadata={"model": self.spec, "name": safe, "saved": time.strftime("%Y-%m-%d %H:%M"),
                            "examples": json.dumps(v.get("examples", {}))[:20000]})
        return {"name": safe, "path": str(path)}

    def list_vectors(self) -> list[dict]:
        out = []
        for f in sorted(self._store("vectors").glob("*.safetensors"), key=lambda f: -f.stat().st_mtime):
            out.append({"name": f.stem, "path": str(f), "saved": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))})
        return out

    def load_vector(self, name: str) -> dict:
        from safetensors import safe_open
        path = self._store("vectors") / f"{name}.safetensors"
        if not path.exists():
            raise SteeringError(f"no saved vector named {name}")
        with safe_open(str(path), framework="pt") as f:
            diff, scale = f.get_tensor("diff"), f.get_tensor("scale")
            meta = f.metadata() or {}
        if diff.shape[0] != len(self.blocks):
            raise SteeringError(f"this vector has {diff.shape[0]} layers but the model has {len(self.blocks)}")
        vid = uuid.uuid4().hex[:12]
        self.vectors = {vid: {"diff": diff, "scale": scale, "examples": json.loads(meta.get("examples") or "{}")}}
        rel = (diff.norm(dim=-1) / scale.clamp_min(1e-6)).tolist()
        return {"id": vid, "layers": [{"layer": i, "relative_norm": r, "norm": float(diff[i].norm())} for i, r in enumerate(rel)],
                "suggested_layer": round(0.25 * (len(rel) - 1)), "n_positive": len(self.vectors[vid]["examples"].get("positive", [])),
                "n_negative": len(self.vectors[vid]["examples"].get("negative", [])), "loaded": name,
                "examples": self.vectors[vid]["examples"]}

    def _persist_edits(self):
        (self._store("edits") / "last-session.json").write_text(json.dumps({"model": self.spec, "edits": [
            {"target": e.get("target", e["param"]), "op": e["op"], "args": e["args"], "enabled": e["enabled"],
             "summary": e["summary"]} for e in self.edits]}, indent=1))

    def saved_edits(self) -> list[dict]:
        f = self._store("edits") / "last-session.json"
        return json.loads(f.read_text()).get("edits", []) if f.exists() else []

    def restore_edits(self) -> list[dict]:
        saved = self.saved_edits()
        self.reset_edits()
        skipped = []
        for e in saved:
            try:
                new = self.add_edit(e.get("target", e.get("param")), e["op"], e["args"])
            except SteeringError as err:            # e.g. an edit type from an older version
                skipped.append(f"{e.get('summary', e['op'])}: {err}")
                continue
            if not e.get("enabled", True):
                self.set_edit(new["id"], enabled=False)
        self.restore_skipped = skipped
        return self.edits

    def save_edited(self, label: str) -> str:
        """Save the edited model (all enabled edits baked in) to the SSD as a loadable folder."""
        from model_viz.core.storage import MODELS_ROOT
        if not any(e["enabled"] for e in self.edits):
            raise SteeringError("no active weight edits to save")
        safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in (label or "edited"))[:40].strip("-") or "edited"
        out = MODELS_ROOT / "edited" / f"{time.strftime('%Y%m%d-%H%M%S')}-{safe}"
        with self.lock:
            self.model.save_pretrained(out, safe_serialization=True)
            self.tok.save_pretrained(out)
            (out / "edits.json").write_text(json.dumps({"base_model": self.spec, "edits": self.edits}, indent=1))
        return str(out)


def _clean(texts, label) -> list[str]:
    texts = [t.strip() for t in (texts or []) if t and t.strip()]
    if not texts:
        raise SteeringError(f"Add at least one {label} example")
    if len(texts) > MAX_TEXTS:
        raise SteeringError(f"At most {MAX_TEXTS} {label} examples")
    if any(len(t) > MAX_TEXT_CHARS for t in texts):
        raise SteeringError(f"Each example must be under {MAX_TEXT_CHARS} characters")
    return texts


# One model in memory at a time (16 GB machine).
_current: SteeringModel | None = None
_load_lock = threading.Lock()


def _free_memory():
    import gc
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload():
    """Drop the steering model (the tuning worker needs the memory)."""
    global _current
    with _load_lock:
        _current = None
        _free_memory()


def get_model(spec: str, num_params: int, remote=None) -> SteeringModel:
    global _current
    with _load_lock:
        if _current is not None and _current.spec == spec:
            return _current
        _current = None
        from model_viz.training import tuning
        if any(j.status == "running" for j in tuning._jobs.values()):
            raise SteeringError("A tuning job is running and is using the model memory; wait for it to finish")
        tuning.release_live()
        _free_memory()
        _current = SteeringModel(spec, num_params, remote)
        return _current


def loaded(spec: str) -> SteeringModel | None:
    return _current if _current is not None and _current.spec == spec else None
