"""Data-flow graphs stored in the file itself (no config.json needed).

  * torch.export programs (.pt2): the file already contains the traced graph.
  * ONNX (.onnx): the file contains the operator graph; module scopes come from
    node names such as /model/layers.0/self_attn/q_proj/MatMul.
  * Core ML (model.mil): the compiled program's operations.

Each arch object exposes the same interface as hf_arch.ArchInfo:
ok, error, arch_name, class_of(tree_path), to_tree(model_path), graph().
"""

from __future__ import annotations

import re
import threading
from collections import defaultdict

from model_viz.architecture.hf_arch import graph_from_exported


def _structure(paths: set[str]):
    paths = {p for p in paths if p}
    leaf = {p for p in paths if not any(q.startswith(p + ".") for q in paths)}
    kids = defaultdict(set)
    for p in paths:
        parts = p.split(".")
        for i in range(1, len(parts)):
            kids[".".join(parts[:i])].add(parts[i])
    # a block stack = several numbered children that each contain sub-modules
    # (not nn.Sequential's numbered leaf layers like mlp.0 / mlp.2)
    blocks = [f"{parent}.{c}" for parent, cs in kids.items()
              if len(cs) > 1 and all(c.isdigit() and f"{parent}.{c}" in kids for c in cs)
              for c in sorted(cs, key=int)]
    return leaf, blocks


class _GraphArch:
    ok = True
    error = None

    def __init__(self, arch_name: str, classes: dict[str, str]):
        self.arch_name = arch_name
        self.classes = classes
        self._graph = None
        self._lock = threading.Lock()

    def align(self, ckpt_names):
        pass

    def to_tree(self, p):
        return p

    def to_model(self, p):
        return p

    def class_of(self, tree_path):
        return self.classes.get(tree_path)

    def graph(self) -> dict:
        with self._lock:
            if self._graph is None:
                try:
                    self._graph = self._build_graph()
                except Exception as e:
                    self._graph = {"error": f"Could not read the graph: {type(e).__name__}: {str(e)[:400]}"}
            return self._graph


class ExportedProgramArch(_GraphArch):
    """A .pt2 file from torch.export.save: graph and module stack are stored in the file."""

    def __init__(self, ep):
        from model_viz.architecture.hf_arch import _norm_path
        classes, paths = {}, set()
        for n in ep.graph.nodes:
            for p, c in (n.meta.get("nn_module_stack") or {}).values():
                p = _norm_path(p)
                paths.add(p)
                classes[p] = (c if isinstance(c, str) else getattr(c, "__name__", str(c))).rsplit(".", 1)[-1]
        sig = ep.graph_signature
        owners = {fqn.rsplit(".", 1)[0] for fqn in list(sig.inputs_to_parameters.values()) + list(sig.inputs_to_buffers.values()) if "." in fqn}
        self.leaf, self.blocks = _structure(paths | owners)
        self.with_params = owners
        self.ep = ep
        super().__init__("torch.export program (.pt2)", classes)

    def _build_graph(self):
        g = graph_from_exported(self.ep, self.classes, self.leaf, self.with_params, self.blocks, self.to_tree)
        g["arch"] = self.arch_name
        g["note"] = "Graph read from the torch.export program stored in the file."
        return g


# ---------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------
_ONNX_PASSTHROUGH = {"Reshape", "Transpose", "Unsqueeze", "Squeeze", "Cast", "Identity", "Flatten",
                     "Expand", "Slice", "Gather", "Split", "Dropout", "CastLike"}
_ONNX_SOURCES = {"Shape", "Constant", "ConstantOfShape", "Range", "Size", "EyeLike"}
_ONNX_LABEL = {"MatMul": "matmul", "Add": "add", "Mul": "mul", "Softmax": "softmax", "Div": "div", "Neg": "neg",
               "Concat": "cat", "Sigmoid": "sigmoid", "Tanh": "tanh", "Sqrt": "sqrt", "Pow": "pow", "Gelu": "gelu",
               "Sub": "sub", "Where": "where", "Erf": "erf", "Gemm": "gemm", "Conv": "conv"}


def _onnx_scope(node) -> str:
    """'/model/layers.0/self_attn/q_proj/MatMul' -> 'model.layers.0.self_attn.q_proj'."""
    name = node.name or ""
    if not name.startswith("/"):
        return ""
    parts = [p for p in name.strip("/").split("/")[:-1] if p]
    return ".".join(parts)


class OnnxArch(_GraphArch):
    def __init__(self, model):
        self.model = model
        g = model.graph
        self.init_names = {i.name for i in g.initializer}
        for n in g.node:     # exporters alias shared weights through Identity nodes
            if n.op_type == "Identity" and n.input and n.input[0] in self.init_names:
                self.init_names.update(n.output)
        scopes = {_onnx_scope(n) for n in g.node}
        owners = set()
        for n in g.node:
            if any(i in self.init_names for i in n.input):
                owners.add(_onnx_scope(n))
        self.leaf, self.blocks = _structure(scopes | owners)
        self.with_params = owners
        super().__init__(f"ONNX graph (opset {model.opset_import[0].version if model.opset_import else '?'})", {})

    def _build_graph(self):
        g = self.model.graph
        producer = {}
        info, order, disp = {}, [], {}
        user_inputs = [i.name for i in g.input if i.name not in self.init_names]

        def add(did, **kw):
            if did not in info:
                info[did] = kw
                order.append(did)

        for name in user_inputs:
            add(f"in:{name}", type="io", label=name, module="", shape=None)
            producer[name] = f"in:{name}"
        for idx, n in enumerate(g.node):
            scope = _onnx_scope(n)
            owner_leaf = next((p for p in sorted(self.leaf, key=len) if scope == p or scope.startswith(p + ".")), None)
            if owner_leaf and owner_leaf in self.with_params and n.op_type not in _ONNX_SOURCES:
                # every op inside a module with weights (Linear = MatMul+Add, Embedding = Gather)
                did = f"mod:{owner_leaf}"
                add(did, type="module", label=owner_leaf.rsplit(".", 1)[-1], module=owner_leaf, cls=None, shape=None)
            elif n.op_type in _ONNX_PASSTHROUGH:
                did = "PASS"
            elif n.op_type in _ONNX_SOURCES:
                did = "SRC"
            else:
                did = f"op:{idx}"
                add(did, type="op", label=_ONNX_LABEL.get(n.op_type, n.op_type.lower()), module=scope, cls=None, shape=None)
            disp[idx] = (did, n)
            for o in n.output:
                producer[o] = idx

        frontier = {}

        def front(tensor) -> frozenset:
            p = producer.get(tensor)
            if p is None:
                return frozenset()
            if isinstance(p, str):
                return frozenset([p])
            if p in frontier:
                return frontier[p]
            did, n = disp[p]
            if did == "SRC":
                res = frozenset()
            elif did == "PASS":
                res = frozenset().union(*(front(i) for i in n.input[:1] if i))   # data input only
            else:
                res = frozenset([did])
            frontier[p] = res
            return res

        edges = set()
        for idx, (did, n) in disp.items():
            if did in ("PASS", "SRC"):
                continue
            for i in n.input:
                if not i or i in self.init_names:
                    continue
                for s in front(i):
                    if s != did:
                        edges.add((s, did))
        add("out", type="io", label="output", module="", shape=None)
        for o in g.output:
            for s in front(o.name):
                edges.add((s, "out"))

        succ, pred = defaultdict(set), defaultdict(set)
        for s, t in edges:
            succ[s].add(t)
            pred[t].add(s)

        def reach(seeds, nb):
            seen, st = set(seeds), list(seeds)
            while st:
                for m in nb[st.pop()]:
                    if m not in seen:
                        seen.add(m)
                        st.append(m)
            return seen
        keep = reach([f"in:{u}" for u in user_inputs], succ) & reach(["out"], pred)
        nodes = []
        for did in order:
            if did not in keep:
                continue
            nd = {"id": did, **info[did], "tree_path": info[did]["module"] or None}
            if nd["type"] == "op" and nd["label"] == "add" and nd["module"] in self.blocks:
                nd["residual"] = True
            nodes.append(nd)
        return {"arch": self.arch_name, "nodes": nodes,
                "edges": [[s, t] for s, t in sorted(edges) if s in keep and t in keep],
                "blocks": [{"path": b, "tree_path": b, "cls": None} for b in self.blocks],
                "classes": {}, "note": "Operator graph read from the ONNX file; module scopes come from node names."}


class CoreMLArch(_GraphArch):
    """Core ML programs (model.mil): the data flow is read from the compiled program."""

    def __init__(self, src):
        self.src = src
        super().__init__("Core ML program", {})
        self.blocks, self.leaf, self.with_params = [], set(), set()
        self.inferred_note = getattr(src, "inferred_note", None)

    def _build_graph(self):
        from model_viz.formats.converted import mil_graph
        g = mil_graph(self.src)
        self.blocks = [b["path"] for b in g["blocks"]]
        g["arch"] = self.arch_name
        return g
