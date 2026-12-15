"""The app's view of real Hub models vs. the model transformers itself builds.

Network test (header-only reads, no weight downloads):
    MODEL_VIZ_NETWORK_TESTS=1 pytest -m network
Checks, per model: every stored parameter maps to a model parameter of the same shape and the
totals agree; module classes in the tree equal the real classes; attention / MLP / norm classes get
those kinds; the data-flow graph traces.
"""
import os
import re

import pytest

pytestmark = [pytest.mark.network,
              pytest.mark.skipif(os.environ.get("MODEL_VIZ_NETWORK_TESTS") != "1", reason="set MODEL_VIZ_NETWORK_TESTS=1")]

MODELS = [
    "google-bert/bert-base-uncased",
    "google/flan-t5-small",
    "google/vit-base-patch16-224",
    "google/siglip-base-patch16-224",
    "openai-community/gpt2",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "google/embeddinggemma-2",
    "google/gemma-4-31B",
    # MoE: per-expert checkpoint tensors are fused by transformers into one [experts, …] parameter
    "allenai/OLMoE-1B-7B-0924",
    "Qwen/Qwen1.5-MoE-A2.7B",
    "mistralai/Mixtral-8x7B-v0.1",
    "openai/whisper-base",                  # speech: traced via its own feature extractor
]
EXPECT = [("attention", re.compile(r"Attention$")), ("mlp", re.compile(r"(MLP|FeedForward)$")),
          ("norm", re.compile(r"(RMSNorm|LayerNorm)$"))]


def _view(repo):
    from model_viz.architecture.hf_arch import ArchInfo
    from model_viz.formats.loaders import open_source
    from model_viz.architecture.tree import build_tree, summarize
    src = open_source(repo)
    arch = ArchInfo(src.config, processor_source=repo)
    assert arch.ok, arch.error
    arch.align(list(src.tensors))
    return src, arch, build_tree(src.tensors, arch, src.config, getattr(src, "st_pipeline", None)), summarize(src, arch)


@pytest.mark.parametrize("repo", MODELS)
def test_matches_transformers(repo):
    src, arch, tree, summary = _view(repo)
    model = arch.model                                        # the same class transformers loads, weightless
    params = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))

    # 1. every stored tensor loads into a model parameter / buffer (transformers' own loading rules),
    #    with the same shape, or several fused into one (MoE experts) whose sizes add up exactly
    b = summary["breakdown"]
    assert b["unused"] == 0 or set(b["unused_names"]) <= set(src.tensors)
    stored_params, into = 0, {}
    for name, meta in src.tensors.items():
        target, what = arch.param_for(name)
        if what == "unused":
            continue
        assert target in params or target in buffers or what == "quant", (name, target)
        if what == "param":
            stored_params += meta.numel
            into.setdefault(target, []).append(meta)
    for target, metas in into.items():
        real = params[target]
        if len(metas) == 1 and metas[0].numel == real.numel():
            assert tuple(real.shape) == tuple(metas[0].shape), (target, real.shape, metas[0].shape)
        else:
            assert sum(m.numel for m in metas) == real.numel(), (target, len(metas))
    assert b["parameters"] == stored_params
    assert b["parameters"] + b["buffers"] + b["unused"] + b.get("quantization", 0) == summary["total_params"]

    # 2. classes and kinds in the tree
    mods = dict(model.named_modules())
    nodes = []

    def walk(n):
        nodes.append(n)
        for c in n.get("children", []):
            walk(c)
    walk(tree)
    checked = 0
    for n in nodes:
        if not n.get("cls") or n.get("weightless") or n.get("path") is None:
            continue
        real = mods.get(arch.to_model(n["path"]))
        if real is None:
            continue
        checked += 1
        assert type(real).__name__ == n["cls"], n["path"]
        for kind, pat in EXPECT:
            if pat.search(type(real).__name__):
                assert n["kind"] in (kind, "mixed"), (n["path"], type(real).__name__, n["kind"])
                break
    assert checked > 5

    # 3. the data flow traces
    g = arch.graph()
    assert "error" not in g, g.get("error")
    assert len(g["nodes"]) > 20 and len(g["edges"]) > 20


@pytest.mark.parametrize("repo,kind", [("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "HubGGUFSource"), ("facebook/opt-125m", "HubConfigSource")])
def test_hub_repos_without_safetensors(repo, kind):
    """GGUF repos (headers over HTTP) and .bin-only repos (structure from config.json) open and trace."""
    from model_viz.core import registry
    item = registry.open_model(repo)
    assert type(item.src).__name__ == kind and item.summary["total_params"] > 1e8
    g = registry.model_graph(repo)
    assert "error" not in g and len(g["nodes"]) > 100
    if kind == "HubGGUFSource":
        st = registry.tensor_stats(repo, "output.weight", False)
        assert abs(st["mean"]) < 0.01 and 0.001 < st["std"] < 0.2        # dequantised real weights
