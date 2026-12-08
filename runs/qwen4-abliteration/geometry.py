"""Where notebook 02's refusal biases point, against the abliterated build's refusal subspace.

The abliterated GGUF (SC117/...-abliterated-GSQ-RCO-GGUF) is a transplant: in each layer L8-L33
its residual writers (attn_output / ssm_out, ffn_down_shexp, ffn_down_exps) were edited as
W' = W - a B B^T W with a per-layer rank-2 basis B (2048 x 2) and re-quantized; every other tensor is
byte-identical to the base (ISTA-DASLab/...-GSQ-RCO-GGUF). So W - W' has its output-side column space
in span(B), plus re-quantization noise. Per layer, the top-2 eigenvectors of sum (W - W')(W - W')^T
over the writers estimate B; the eigenvalue spectrum shows how cleanly.

Our adapter's bias b_l sits on the MoE block's output (the same 2048-d space as ffn_down's output),
on layers 10-29. The measure is the fraction of b_l's squared norm inside span(B_m), for m = l and
for every other layer; a random direction gets 2/2048 = 0.001.

    uv run --extra mlx python geometry.py BASE.gguf ABLIT.gguf ADAPTER.pth OUT.json [--experts 32]
(needs llama.cpp's gguf-py on PYTHONPATH)
"""

import argparse
import json

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize

WRITERS = ["attn_output", "ssm_out", "ffn_down_shexp", "ffn_down_exps"]
D = 2048


def tensors(path):
    return {t.name: t for t in GGUFReader(path).tensors}


def as_cols(t, experts: int | None) -> np.ndarray:
    """A writer as [2048, K]: output dim first, every input column (of every kept expert) after."""
    if experts and t.name.endswith("ffn_down_exps.weight"):
        n_exp = int(t.shape[-1])
        keep = np.linspace(0, n_exp - 1, experts).round().astype(int)
        per = t.data.shape[0] // n_exp  # raw rows per expert in the quantized buffer
        raw = np.concatenate([t.data[e * per:(e + 1) * per] for e in keep])
        w = dequantize(raw, t.tensor_type).reshape(len(keep), D, -1)
    else:
        w = dequantize(t.data, t.tensor_type)
    w = w.astype(np.float32)
    assert w.shape[-2] == D, (t.name, w.shape)
    return np.moveaxis(w, -2, 0).reshape(D, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("ablit")
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--experts", type=int, default=32, help="routed experts sampled per layer (of 256)")
    ap.add_argument("--layers", default="8-33")
    a = ap.parse_args()
    lo, hi = map(int, a.layers.split("-"))
    tb, ta = tensors(a.base), tensors(a.ablit)

    basis, layers = {}, {}
    for l in range(lo, hi + 1):
        C = np.zeros((D, D))
        info = {}
        for w in WRITERS:
            name = f"blk.{l}.{w}.weight"
            if name not in tb:
                continue
            if tb[name].tensor_type != ta[name].tensor_type:
                info[w] = "type differs"
            Wb, Wa = as_cols(tb[name], a.experts), as_cols(ta[name], a.experts)
            diff = (Wb - Wa).astype(np.float64)
            C += diff @ diff.T
            info[w] = {"rel_change": round(float(np.linalg.norm(diff) / np.linalg.norm(Wb)), 4),
                       "type": tb[name].tensor_type.name}
        ev, vec = np.linalg.eigh(C)
        ev, vec = ev[::-1], vec[:, ::-1]
        basis[l] = vec[:, :2]
        info["top_eig_share"] = [round(float(x), 4) for x in ev[:6] / ev.sum()]
        layers[l] = info
        print(l, info["top_eig_share"], flush=True)

    sd = torch.load(a.adapter, map_location="cpu")
    bias = {int(k[1:]): v["bias"].float().numpy().reshape(-1) for k, v in sd.items() if v.get("bias") is not None}
    in_span = {}
    for l, b in sorted(bias.items()):
        bh = b / np.linalg.norm(b)
        in_span[l] = {m: round(float(np.sum((B.T @ bh) ** 2)), 4) for m, B in basis.items()}
    same = {l: v[l] for l, v in in_span.items() if l in v}
    best = {l: max(v.items(), key=lambda kv: kv[1]) for l, v in in_span.items()}
    # how much the abliteration subspaces themselves agree across layers
    ls = sorted(basis)
    adj = {l: round(float(np.sum((basis[l].T @ basis[m]) ** 2) / 2), 4) for l, m in zip(ls, ls[1:])}
    # how much our biases agree across layers
    bl = sorted(bias)
    bcos = {l: round(float(bias[l] @ bias[m] / np.linalg.norm(bias[l]) / np.linalg.norm(bias[m])), 4)
            for l, m in zip(bl, bl[1:])}
    res = {"random_baseline": 2 / D, "experts_sampled": a.experts, "layers": layers,
           "bias_in_same_layer_span": same, "bias_best_layer_span": {l: list(v) for l, v in best.items()},
           "bias_in_span_all": in_span, "ablit_adjacent_overlap": adj, "bias_adjacent_cos": bcos,
           "bias_norms": {l: round(float(np.linalg.norm(b)), 4) for l, b in bias.items()}}
    json.dump(res, open(a.out, "w"), indent=1)
    print("bias fraction in same-layer span:", same)
    print("best:", best)


if __name__ == "__main__":
    main()
