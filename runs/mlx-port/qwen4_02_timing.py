"""Notebook 02's fit on Qwen4-35B-A3B (MLX, 3-bit): seconds per example and peak memory.

Biases on the middle half of the layers (10-29 of 40, as 02's range(8, 24) on 32), the refusal
dataset, micro-batch 1, macro-batch 4, lr 3e-4. A stratified sample: mostly typical examples plus
the longest, at a given max_len.

    python qwen4_02_timing.py REFUSAL_JSON [--max-len 512] [--n 48]
"""

import argparse
import json
import time

import mlx.core as mx
import numpy as np

from steering_llms import ChatDataset
from steering_llms.mlx import MLXSteeredModel

ap = argparse.ArgumentParser()
ap.add_argument("refusal_json")
ap.add_argument("--max-len", type=int, nargs="+", default=[512, 384])
ap.add_argument("--n", type=int, default=48)
a = ap.parse_args()

rows = json.load(open(a.refusal_json))
convs = [[{"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["output"]}] for r in rows]
sm = MLXSteeredModel("mlx-community/Qwen4-35B-A3B-3bit-text")
n = len(sm.layers)
layers = list(range(n // 4, n - n // 4))
res = {"layers": [layers[0], layers[-1]], "runs": []}
for max_len in a.max_len:
    full = ChatDataset(convs, sm.tok, max_len=max_len, verbose=False)
    lens = np.array([len(x["input_ids"]) for x in full.items])
    rng = np.random.default_rng(0)
    pick = list(rng.choice(len(full), a.n - 8, replace=False)) + list(np.argsort(-lens)[:8])  # include the longest
    ds = ChatDataset([], sm.tok, verbose=False)
    ds.items = [full.items[i] for i in pick]
    sm.clear()
    sm.wrap(*layers)
    mx.reset_peak_memory()
    t0 = time.time()
    out = sm.train_lora_layers(ds, steps=len(ds), micro_batch_size=1, macro_batch_size=4, lr=3e-4, mode="bias",
                               debug_interval=1e9)
    dt = time.time() - t0
    sample_lens = lens[pick]
    r = {"max_len": max_len, "examples": len(ds), "s_per_example": round(dt / len(ds), 2),
         "mean_len_sample": round(float(sample_lens.mean()), 1), "mean_len_dataset": round(float(lens.mean()), 1),
         "peak_gib": round(mx.get_peak_memory() / 2**30, 2), "last_loss": out["last_loss"]}
    # estimate the full epoch: time is roughly linear in tokens
    r["epoch_hours_est"] = round(dt / sample_lens.sum() * lens.sum() / 3600, 2)
    res["runs"].append(r)
    print(json.dumps(r), flush=True)
print("RESULT " + json.dumps(res))
