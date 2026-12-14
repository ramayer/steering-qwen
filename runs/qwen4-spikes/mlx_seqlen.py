"""Peak MLX memory of one forward + backward (a bias on one MoE block's output) by sequence length,
for Qwen4-35B-A3B 3-bit on a 24 GB Mac. Reuses mlx_spike.py's memory-mapped n-gram tables.

    python mlx_seqlen.py [--checkpoint] [--lengths 64 128 256 512]
"""

import argparse
import json

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

from mlx_spike import BiasedBlock, gib, mmap_ngram_tables

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-3bit-text")
ap.add_argument("--layer", type=int, default=20)
ap.add_argument("--checkpoint", action="store_true", help="recompute each decoder layer in the backward pass")
ap.add_argument("--lengths", type=int, nargs="+", default=[64, 128, 256, 512])
a = ap.parse_args()

model, tok = load(a.model, lazy=True)
mmap_ngram_tables(model, a.model, check=False)
mx.eval(model.parameters())
layer = model.layers[a.layer]
layer.mlp = BiasedBlock(layer.mlp, model.args.text.hidden_size)
model.freeze()
layer.mlp.unfreeze(keys=["bias"], recurse=False)
model.train()
if a.checkpoint:
    from mlx_lm.tuner.trainer import grad_checkpoint

    grad_checkpoint(model.layers[0])  # patches the DecoderLayer class, so every layer

base = tok.encode("The quick brown fox jumps over the lazy dog. " * 200)


def loss_fn(m, ids):
    logits = m(ids[:, :-1]).astype(mx.float32)
    return nn.losses.cross_entropy(logits, ids[:, 1:]).mean()


vg = nn.value_and_grad(model, loss_fn)
for n in a.lengths:
    ids = mx.array(base[:n])[None]
    mx.reset_peak_memory()
    try:
        loss, g = vg(model, ids)
        mx.eval(loss, g)
        print(json.dumps({"seq_len": n, "peak_gib": gib(mx.get_peak_memory()), "ok": True}), flush=True)
    except RuntimeError as e:
        print(json.dumps({"seq_len": n, "ok": False, "error": str(e)[:120]}), flush=True)
        break
    del loss, g
    mx.clear_cache()
