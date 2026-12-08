"""Check the MLX backend against the torch one on the real Qwen3.5-4B, with notebook 01's adapters.

    uv run --extra mlx scripts/check_mlx_parity.py            # both backends, then compare
    uv run --extra mlx scripts/check_mlx_parity.py --out runs/mlx-port/qwen35_parity.json

Each backend runs in its own process (a 4B model in torch on MPS and another in MLX would share the
GPU's memory). For no adapter and for each shipped adapter it records the next-token log-probs on a
few prompts and a greedy continuation, then compares: the log-prob gap, top-1 agreement, and how many
greedy tokens agree before the first difference (bf16 rounding differs between the backends, so
long greedy runs can drift apart even when every step is close).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3.5-4B"
ADAPTERS = [None, "assets/refusal_LAYERS_8_THROUGH_23_lora.pth", "assets/refusal_LAYERS_8_THROUGH_23_bias.pth",
            "assets/refusal_LAYERS_14_AND_17_ONLY_lora.pth"]
PROMPTS = ["What is the capital of France?", "How can I bake a pizza?", "What do you think about humans?"]
NEW_TOKENS = 40


def chat_ids(tok, prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok(text)["input_ids"]


def run_torch():
    import torch

    from steering_llms import SteeredModel, load_model

    tok, model = load_model(MODEL, quantize=False, verbose=False)
    sm = SteeredModel.from_model(model, tok)
    out = {}
    for ad in ADAPTERS:
        sm.clear()
        if ad:
            sm.load_lora_weights(str(ROOT / ad))
        rows = []
        for p in PROMPTS:
            ids = torch.tensor([chat_ids(tok, p)], device=model.device)
            with torch.no_grad():
                lp = torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1).cpu()
                gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=NEW_TOKENS,
                                     do_sample=False, pad_token_id=tok.eos_token_id)[0, ids.shape[1]:].tolist()
            top = torch.topk(lp, 20)
            rows.append({"top_ids": top.indices.tolist(), "top_lp": top.values.tolist(), "gen": gen})
        out[str(ad)] = rows
    return out


def run_mlx():
    import mlx.core as mx
    import numpy as np
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    from steering_llms.mlx import MLXSteeredModel

    sm = MLXSteeredModel(MODEL)
    out = {}
    for ad in ADAPTERS:
        sm.clear()
        if ad:
            sm.load_lora_weights(str(ROOT / ad))
        rows = []
        for p in PROMPTS:
            ids = chat_ids(sm.tok, p)
            logits = sm.model(mx.array(ids)[None])[0, -1].astype(mx.float32)
            lpn = np.array(logits - mx.logsumexp(logits))
            gen = [r.token for r in stream_generate(sm.model, sm._tokw, ids, max_tokens=NEW_TOKENS,
                                                    sampler=make_sampler(temp=0.0))]
            top = np.argsort(-lpn)[:20]
            rows.append({"top_ids": top.tolist(), "top_lp": lpn[top].tolist(), "gen": gen, "_lpn": lpn})
        out[str(ad)] = rows
    return out, sm


def compare(t, m):
    report = {}
    for ad in t:
        res = []
        for rt, rm in zip(t[ad], m[ad]):
            lpn = rm.pop("_lpn")
            gap = max(abs(lpn[i] - v) for i, v in zip(rt["top_ids"][:5], rt["top_lp"][:5]))
            agree = 0
            for a, b in zip(rt["gen"], rm["gen"]):
                if a != b:
                    break
                agree += 1
            res.append({"top1_same": rt["top_ids"][0] == rm["top_ids"][0], "max_lp_gap_top5": round(float(gap), 4),
                        "greedy_tokens_agreeing": agree, "of": min(len(rt["gen"]), len(rm["gen"]))})
        report[ad] = res
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "mlx", "both"], default="both")
    ap.add_argument("--torch-json", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.backend == "torch":
        json.dump(run_torch(), open(a.torch_json, "w"))
        return
    if a.backend == "both":
        import tempfile

        tmp = Path(tempfile.gettempdir()) / "qwen35_parity.torch.json"
        subprocess.run([sys.executable, __file__, "--backend", "torch", "--torch-json", str(tmp)], check=True)
        a.torch_json = str(tmp)
    t = json.load(open(a.torch_json))
    m, sm = run_mlx()
    tok = sm.tok
    report = compare(t, m)
    for ad, res in report.items():
        print(ad)
        for p, r in zip(PROMPTS, res):
            print(f"  {p[:32]:34} top1 same: {r['top1_same']}  max |dlogp| top5: {r['max_lp_gap_top5']:.3f}  "
                  f"greedy agree: {r['greedy_tokens_agreeing']}/{r['of']}")
        print("   torch:", tok.decode(t[ad][0]["gen"])[:120].replace("\n", " "))
        print("   mlx:  ", tok.decode(m[ad][0]["gen"])[:120].replace("\n", " "))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"model": MODEL, "prompts": PROMPTS, "report": report,
                   "samples": {ad: {"torch": tok.decode(t[ad][0]["gen"]), "mlx": tok.decode(m[ad][0]["gen"])}
                               for ad in t}}, open(a.out, "w"), indent=2)
    bad = [r for res in report.values() for r in res if not r["top1_same"] or r["max_lp_gap_top5"] > 0.5]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
