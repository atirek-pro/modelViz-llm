"""Inspect the layers / weights of the Gemma 3 model loaded via Tunix (Flax NNX)."""

import jax
import jax.numpy as jnp
from flax import nnx

from train_qlora import load_base_model, apply_qlora


def num_params(tree) -> int:
    return sum(x.size for x in jax.tree_util.tree_leaves(tree))


def print_modules(model):
    """1. Walk the module tree: every sub-module with its path and type."""
    print("\n=== Module tree ===")
    for path, node in nnx.iter_graph(model):
        if isinstance(node, nnx.Module):
            name = "/".join(map(str, path)) or "<root>"
            print(f"{name:60s} {type(node).__name__}")


def print_params(model, var_type=nnx.Param):
    """2. Every weight tensor: path, shape, dtype, sharding."""
    print(f"\n=== {var_type.__name__} tensors ===")
    state = nnx.state(model, var_type)
    for path, leaf in jax.tree_util.tree_leaves_with_path(state):
        print(f"{jax.tree_util.keystr(path):80s} {str(leaf.shape):22s} {leaf.dtype}")
    print(f"Total {var_type.__name__}: {num_params(state):,}")


def print_per_layer(model):
    """3. Loop over the transformer blocks one by one."""
    print("\n=== Per transformer block ===")
    print("embedder:", num_params(nnx.state(model.embedder)), "params")
    for i, block in enumerate(model.layers):
        st = nnx.state(block, nnx.Param)
        print(f"layer {i:2d}: {type(block).__name__}  {num_params(st):,} params")


def inspect_one_layer(model, idx=0):
    """4. Drill into a single block and read actual weight values."""
    block = model.layers[idx]
    print(f"\n=== Layer {idx} ===")
    print(block)                       # NNX pretty-prints the sub-modules + shapes

    # Access a specific weight (names follow Tunix's Gemma 3 implementation)
    w = block.mlp.gate_proj.kernel.value
    print("gate_proj kernel:", w.shape, w.dtype)
    print("  mean / std:", float(jnp.mean(w)), float(jnp.std(w)))
    print("  first values:", w.reshape(-1)[:8])


if __name__ == "__main__":
    model = load_base_model()

    print(model.config if hasattr(model, "config") else "")
    print_modules(model)
    print_params(model)
    print_per_layer(model)
    inspect_one_layer(model, idx=0)

    # After QLoRA: see only the trainable adapter weights
    lora_model = apply_qlora(model)
    print_params(lora_model, nnx.LoRAParam)
