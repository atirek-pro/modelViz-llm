"""
SFT + QLoRA fine-tuning of Gemma 3 4B (instruction-tuned) in pure JAX.

Stack:
  - Tunix  (google/tunix)   : JAX-native post-training lib, has Gemma 3 + PeftTrainer
  - Qwix   (google/qwix)    : injects LoRA adapters and NF4-quantizes the frozen base weights (= QLoRA)
  - Flax NNX                : model definition
  - Optax                   : optimizer

Run on a TPU (Kaggle / Colab / GCP) or NVIDIA GPU. On Apple Silicon JAX only
runs on CPU, which is far too slow for a 4B model.
"""

import os

# Keep downloads and checkpoints on the external SSD when it's plugged in (local runs).
# On Colab / Kaggle / a TPU VM there's no SSD, so this falls back to local folders.
from model_viz.core.storage import configure_storage

MODELS_ROOT = configure_storage(required=False)

import jax
import jax.numpy as jnp
import numpy as np
import optax
import qwix
from datasets import load_dataset
from flax import nnx
from tunix.generate import tokenizer_adapter as tokenizer_lib
from tunix.models.gemma3 import model as gemma3_lib
from tunix.models.gemma3 import params as gemma3_params
from tunix.sft import peft_trainer, utils

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
CKPT_PATH = "gs://gemma-data/checkpoints/gemma3-4b-it"         # Orbax checkpoint
TOKENIZER_PATH = "gs://gemma-data/tokenizers/tokenizer_gemma3.model"
DATASET = "HuggingFaceH4/no_robots"   # any dataset with prompt/response pairs
MAX_LEN = 512
BATCH_SIZE = 4
MAX_STEPS = 500
LR = 2e-4
LORA_RANK = 16
LORA_ALPHA = 32.0
CKPT_OUT = str(MODELS_ROOT / "checkpoints" / "gemma3-4b-qlora") if MODELS_ROOT else os.path.abspath("./ckpts/gemma3-4b-qlora")

# Mesh: shard model with FSDP across all available accelerators.
MESH = jax.make_mesh((jax.device_count(), 1), ("fsdp", "tp"))


# ----------------------------------------------------------------------------
# 1. Load base Gemma 3 4B
# ----------------------------------------------------------------------------
def load_base_model():
    config = gemma3_lib.ModelConfig.gemma3_4b()
    model = gemma3_params.create_model_from_checkpoint(CKPT_PATH, config, MESH)
    return model


# ----------------------------------------------------------------------------
# 2. Wrap with QLoRA (LoRA adapters + NF4-quantized frozen base weights)
# ----------------------------------------------------------------------------
def apply_qlora(base_model):
    lora_provider = qwix.LoraProvider(
        # attention + MLP projections in Tunix's Gemma 3 implementation
        module_path=".*q_einsum|.*kv_einsum|.*attn_vec_einsum|.*gate_proj|.*up_proj|.*down_proj",
        rank=LORA_RANK,
        alpha=LORA_ALPHA,
        weight_qtype="nf4",   # <- this is what makes it QLoRA; drop it for plain LoRA
        tile_size=256,
    )
    model_input = base_model.get_model_input()
    lora_model = qwix.apply_lora_to_model(base_model, lora_provider, **model_input)

    # Re-apply sharding to the new (quantized + adapter) params.
    with MESH:
        state = nnx.state(lora_model)
        pspecs = nnx.get_partition_spec(state)
        nnx.update(lora_model, jax.lax.with_sharding_constraint(state, pspecs))
    return lora_model


# ----------------------------------------------------------------------------
# 3. SFT data: Gemma chat template, loss only on the model's response
# ----------------------------------------------------------------------------
def format_example(tokenizer, prompt: str, response: str):
    prompt_text = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    response_text = f"{response}<end_of_turn>\n"

    p_ids = [tokenizer.bos_id()] + tokenizer.encode(prompt_text)
    r_ids = tokenizer.encode(response_text) + [tokenizer.eos_id()]

    ids = (p_ids + r_ids)[:MAX_LEN]
    mask = ([0] * len(p_ids) + [1] * len(r_ids))[:MAX_LEN]   # 1 = compute loss

    pad = MAX_LEN - len(ids)
    ids += [tokenizer.pad_id()] * pad
    mask += [0] * pad
    return np.array(ids, np.int32), np.array(mask, np.int32)


def make_dataset(tokenizer, split: str, num_epochs: int | None = None):
    ds = load_dataset(DATASET, split=split)

    def to_pair(ex):
        # no_robots stores a list of chat messages; take first user/assistant turn
        msgs = ex["messages"]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        asst = next(m["content"] for m in msgs if m["role"] == "assistant")
        return user, asst

    def gen():
        epoch = 0
        while num_epochs is None or epoch < num_epochs:
            for batch in ds.shuffle(seed=epoch).iter(batch_size=BATCH_SIZE, drop_last_batch=True):
                rows = [dict(zip(batch, v)) for v in zip(*batch.values())]
                toks, masks = zip(*(format_example(tokenizer, *to_pair(r)) for r in rows))
                yield peft_trainer.TrainingInput(
                    input_tokens=np.stack(toks), input_mask=np.stack(masks)
                )
            epoch += 1

    return gen()


def gen_model_input_fn(tokenizer):
    def fn(x: peft_trainer.TrainingInput):
        pad_mask = x.input_tokens != tokenizer.pad_id()
        return {
            "input_tokens": x.input_tokens,
            "input_mask": x.input_mask,
            "positions": utils.build_positions_from_mask(pad_mask),
            "attention_mask": utils.make_causal_attn_mask(pad_mask),
        }
    return fn


# ----------------------------------------------------------------------------
# 4. Train
# ----------------------------------------------------------------------------
def main():
    print("Devices:", jax.devices())
    tokenizer = tokenizer_lib.Tokenizer(tokenizer_path=TOKENIZER_PATH)

    base = load_base_model()
    model = apply_qlora(base)

    train_ds = make_dataset(tokenizer, "train")
    eval_ds = make_dataset(tokenizer, "test", num_epochs=1)

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(0.0, LR, 50, MAX_STEPS), weight_decay=0.0),
    )

    training_config = peft_trainer.TrainingConfig(
        max_steps=MAX_STEPS,
        eval_every_n_steps=100,
        checkpoint_root_directory=CKPT_OUT,   # saves only the LoRA params
    )

    trainer = peft_trainer.PeftTrainer(model, optimizer, training_config)
    trainer = trainer.with_gen_model_input_fn(gen_model_input_fn(tokenizer))

    with MESH:
        trainer.train(train_ds, eval_ds)

    print("Done. LoRA checkpoints in", CKPT_OUT)


if __name__ == "__main__":
    main()
