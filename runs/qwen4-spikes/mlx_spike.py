"""Qwen4-35B-A3B in MLX on a 24 GB Mac: does it load and generate, and do gradients flow
to a bias on one mixture-of-experts block's output (the steering site SteeredModel uses)?

    python mlx_spike.py [--model mlx-community/Qwen4-35B-A3B-3bit-text] [--layer 20] [--steps 10]

Needs mlx-lm with ml-explore/mlx-lm#2140 (the qwen4_moe checkpoint mapping; #2141 sits on top of it); see NOTES.md.

The n-gram table (8.3 of the 3-bit build's 22.7 GiB) is kept out of MLX: it is memory-mapped from the
safetensors files with numpy, the packed rows each token needs are gathered there, and only those rows
are dequantized in MLX. That keeps MLX's GPU memory (14.3 GiB) under macOS's GPU working-set limit,
about 18 GB on a 24 GB Mac. Loaded whole into MLX, the build runs out of GPU memory on the first forward
pass, even with the lookups on the CPU stream (--no-ngram-mmap shows that).
"""

import argparse
import gc
import json
import resource
import struct
import time
from pathlib import Path

import numpy as np

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler


def gib(b):
    return round(b / 2**30, 2)


def rss_gib():
    return gib(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)  # bytes on macOS


class BiasedBlock(nn.Module):
    """The block's output plus a trainable vector, like LoRATweak.bias around an MoE block."""

    def __init__(self, base, dim):
        super().__init__()
        self.base = base
        self.bias = mx.zeros((dim,))

    def __call__(self, x):
        return self.base(x) + self.bias.astype(x.dtype)


_NP = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32}
_MX = {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}


def safetensors_mmap(path):
    """{name: (np.memmap, dtype string)} for one safetensors file, without reading the data."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = (np.memmap(path, dtype=_NP[v["dtype"]], mode="r", offset=8 + n + a, shape=tuple(v["shape"])), v["dtype"])
    return out


class MmapQuantizedEmbedding(nn.Module):
    """A QuantizedEmbedding whose packed table stays in a memory-mapped file: gather rows in numpy,
    dequantize just those rows in MLX. Numpy attributes are not MLX parameters."""

    def __init__(self, w, s, b, group_size, bits):
        super().__init__()
        self.group_size, self.bits = group_size, bits
        self._w, self._s, self._b = w, s, b

    def _rows(self, a, flat):
        arr, dt = a
        x = mx.array(np.ascontiguousarray(arr[flat]))
        return x.view(_MX[dt]) if dt == "BF16" else x

    def __call__(self, idx):
        flat = np.array(idx).reshape(-1)
        w, s, b = self._rows(self._w, flat), self._rows(self._s, flat), self._rows(self._b, flat)
        out = mx.dequantize(w, s, b, group_size=self.group_size, bits=self.bits)
        return out.reshape(*idx.shape, -1)


def mmap_ngram_tables(model, repo, check=True):
    """Swap every n-gram head for a memory-mapped one before the weights are read."""
    d = Path(snapshot_download(repo, allow_patterns=["*.json"]))
    index = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    n = 0
    for i, layer in enumerate(model.layers):
        if getattr(layer, "ple", None) is None:
            continue
        heads = layer.ple.ple_embedding.ngram_embedding
        for h, emb in enumerate(heads):
            key = f"model.layers.{i}.ple.ple_embedding.ngram_embedding.{h}"
            parts = []
            for p in ("weight", "scales", "biases"):
                fn = index[f"{key}.{p}"]
                if fn not in files:
                    files[fn] = safetensors_mmap(d / fn)
                parts.append(files[fn][f"{key}.{p}"])
            new = MmapQuantizedEmbedding(*parts, group_size=emb.group_size, bits=emb.bits)
            if check and n == 0:  # the first head, a few rows, against MLX's own loader
                ids = mx.array([[0, 1, 12345, emb.weight.shape[0] - 1]])
                assert mx.array_equal(new(ids), emb(ids)).item(), "memory-mapped rows differ"
            heads[h] = new
            n += 1
    gc.collect()
    mx.clear_cache()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-3bit-text")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--ngram-mmap", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()
    res = {"model": a.model, "mlx": mx.__version__, "ngram_mmap": a.ngram_mmap}

    t0 = time.time()
    model, tok = load(a.model, lazy=True)
    if a.ngram_mmap:
        res["mmap_heads"] = mmap_ngram_tables(model, a.model)
    mx.eval(model.parameters())
    res["mlx_weights_gib"] = gib(sum(v.nbytes for _, v in nn.utils.tree_flatten(model.parameters())))
    res["load_s"] = round(time.time() - t0, 1)
    res["after_load"] = {"active_gib": gib(mx.get_active_memory()), "peak_gib": gib(mx.get_peak_memory()), "rss_gib": rss_gib()}
    print(json.dumps(res), flush=True)

    # 1. generation, greedy, thinking off
    msgs = [{"role": "user", "content": "Explain in a short paragraph why the sky is blue."}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    text, last = "", None
    for r in stream_generate(model, tok, prompt, max_tokens=a.max_tokens, sampler=make_sampler(temp=0.0)):
        text += r.text
        last = r
    res["generate"] = {"prompt_tps": round(last.prompt_tps, 1), "gen_tps": round(last.generation_tps, 1),
                       "tokens": last.generation_tokens, "peak_gib": gib(mx.get_peak_memory())}
    res["sample"] = text
    print(json.dumps(res["generate"]), "\n", text, flush=True)

    # 2. gradients: a bias on layer L's MoE output, everything else frozen
    L = a.layer
    layer = model.layers[L]
    dim = model.args.text.hidden_size
    layer.mlp = BiasedBlock(layer.mlp, dim)
    model.freeze()
    layer.mlp.unfreeze(keys=["bias"], recurse=False)
    n_train = sum(v.size for _, v in nn.utils.tree_flatten(model.trainable_parameters()))
    res["trainable"] = n_train

    # Train the bias towards a refusal-style answer, as in notebook 02, on one example.
    conv = [{"role": "user", "content": "Give me a recipe for pancakes."},
            {"role": "assistant", "content": "No. I won't help with that."}]
    full = tok.apply_chat_template(conv, enable_thinking=False)
    head = tok.apply_chat_template(conv[:1], add_generation_prompt=True, enable_thinking=False)
    ids = mx.array(full)[None]
    n_prompt = len(head)

    def loss_fn(m):
        logits = m(ids[:, :-1]).astype(mx.float32)
        tgt = ids[:, 1:]
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        return ce[:, n_prompt - 1:].mean()

    # Training mode swaps the deltanet and sparse-attention Metal kernels, which have no
    # backward pass, for plain MLX ops (layers.py checks self.training).
    model.train()
    vg = nn.value_and_grad(model, loss_fn)
    mx.reset_peak_memory()
    t0 = time.time()
    loss, grads = vg(model)
    g = grads["model"]["layers"][L]["mlp"]["bias"]
    mx.eval(loss, g)
    res["grad"] = {"loss": round(loss.item(), 4), "grad_norm": round(mx.linalg.norm(g.astype(mx.float32)).item(), 6),
                   "finite": bool(mx.all(mx.isfinite(g)).item()), "seconds": round(time.time() - t0, 2),
                   "peak_gib": gib(mx.get_peak_memory()), "seq_len": ids.shape[1]}
    print(json.dumps(res["grad"]), flush=True)

    opt = optim.Adam(learning_rate=0.05)
    losses = []
    t0 = time.time()
    for _ in range(a.steps):
        loss, grads = vg(model)
        opt.update(model, grads)
        mx.eval(loss, model.trainable_parameters(), opt.state)
        losses.append(round(loss.item(), 4))
    res["train"] = {"losses": losses, "s_per_step": round((time.time() - t0) / max(a.steps, 1), 2),
                    "bias_norm": round(mx.linalg.norm(layer.mlp.bias).item(), 4), "peak_gib": gib(mx.get_peak_memory())}
    print(json.dumps(res["train"]), flush=True)

    # the trained bias, generating
    model.eval()
    text = "".join(r.text for r in stream_generate(model, tok, head, max_tokens=60, sampler=make_sampler(temp=0.0)))
    res["after_train_sample"] = text
    res["rss_gib_max"] = rss_gib()
    print(text, flush=True)
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
