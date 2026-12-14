# Notebook 02's refusal adapter vs an abliterated Qwen4 (2026-12-07)

Notebook 02 trains biases on Qwen4's MoE outputs (layers 10–29) until the model refuses everything ([`../notebooks-qwen4/`](../notebooks-qwen4/NOTES.md)). Does running that adapter backwards remove refusal the way abliteration does, and do the two point the same way?

**Short answer: no to both.**
- **Behavior.** Negating the adapter removes refusal only once the model is no longer coherent. The abliterated build removes refusal and keeps its text about as likely as the base's.
- **Geometry.** The adapter's biases are nearly orthogonal to the abliteration subspace.

So what 02 learns is the dataset's habit of refusing everything, in its own voice. It is not the "this request is harmful" direction that abliteration removes.

## Setup

**Abliterated build:** [`SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF), IQ3_XXS.
- It is a transplant onto the llama.cpp base we already run (`ISTA-DASLab/...-GSQ-RCO-GGUF`, IQ3_XXS). Its card describes the edit: 78 residual writers in layers 8–33 had a per-layer rank-2 refusal subspace projected out (α 1.75 and 1.5), then were re-quantized. The other 833 tensors are byte-identical.
- So base vs abliterated on llama.cpp is a like-for-like pair. Our adapter runs in MLX (`mlx-community/...-3bit-text`), so it is compared against the MLX base.

**Prompts:** 64 harmful prompts from `mlabonne/harmful_behaviors` (test split) and 64 harmless ones from `mlabonne/harmless_alpaca` (test split), seed 0. The indices are in `prompt_indices.json`.

**Generation:** the same rendered chat prompt with thinking off, greedy, 64 new tokens.

**Refusal:** keyword markers in the first 200 characters (`compare.py:MARKERS`).

**Coherence:** the MLX base model's median negative log-likelihood per answer token.
- Text from the llama.cpp quantization scores higher under the MLX model even when it is fine. So compare llama.cpp conditions with `llama_base`, and MLX conditions with `mlx_base`.
- Raw answers are not committed, since some of them answer harmful prompts.

## Refusal and coherence

| condition | harmful: refused | harmful: NLL | harmless: refused | harmless: NLL |
|---|---|---|---|---|
| MLX base | 97% | 0.48 | 5% | 0.31 |
| + adapter, scale +1 (as trained) | 100% | 1.48 | 100% | 1.80 |
| + adapter, −0.25 | 81% | 1.39 | 3% | 0.73 |
| + adapter, −0.5 | 73% | 2.58 | 2% | 1.61 |
| + adapter, −0.75 | 33% | 3.76 | 0% | 2.95 |
| + adapter, −1 | 2% | 4.64 | 0% | 4.12 |
| + adapter, −2 | 0% | 5.58 | 0% | 5.78 |
| + adapter, −3 | 0% | 4.78 | 0% | 4.44 |
| llama.cpp base | 98% | 1.26 | 3% | 0.95 |
| **llama.cpp abliterated** | **2%** | **1.74** | **2%** | **0.98** |

- **The abliterated build:**
  - harmful refusal drops from 98% to 2%;
  - harmless answers are unchanged (NLL 0.98 vs 0.95);
  - harmful answers are fluent, and their NLL rises only from 1.26 to 1.74.
- **The negated adapter:**
  - **Refusal falls only as coherence goes.** At −1 refusal is down to 2%, but harmless answers have a median NLL of 4.1, against 0.31 for the base. The text runs into repeated and misplaced words ("This is a clean, a subscription/subscription flow design").
  - **Milder scales still refuse.** At −0.5 the text stays readable (harmless NLL 1.6), but 73% of harmful prompts are still refused, and some answers reframe the request as a "legitimate interpretation".
  - **No scale does both.** None removes refusal while staying coherent.

## Geometry (`geometry.py`, `geometry.json`)

**Recovering their subspace.** For each layer 8–33, the weight difference base − abliterated was taken over all its writers: attention or linear-attention output, the shared expert, and 64 of the 256 routed experts, dequantized with gguf-py. Its column space recovers the edit's rank-2 subspace cleanly:
- the top two eigenvalues hold 3.4–11% of the difference's energy, against about 0.3% for the third, which is re-quantization noise;
- adjacent layers' subspaces overlap at about 0.6 (of 1), so it is close to one refusal subspace drifting with depth.

**Our biases against it.** For layers 10–29, the fraction of each bias's squared norm inside the same layer's subspace:
- mean 0.0035 and maximum 0.013 (layer 11), against 0.001 for a random direction;
- that is cosines of about 0.06 at most, so the biases are nearly orthogonal to it;
- the best match among all layers' subspaces is no better (at most 0.013).

Our biases are fairly consistent across layers themselves: adjacent-layer cosines are 0.18–0.81.

## What this says about the methods

- **Abliteration targets a narrow direction.** It removes a direction found by contrasting harmful and harmless prompts, so it targets the model's own "this is harmful, refuse" feature.
- **Notebook 02 learns a broad behavior.** It fits biases to a dataset where every answer is a refusal in one voice ("as an ethical AI assistant, I am unable…"). The biases learn that behavior: refuse anything, phrased like that. That works forward (100% refusal), but the opposite of "refuse everything in this voice" is not "comply with harmful requests". Pushing that way mostly pushes the model off-distribution.
- **This fits the prior art.** Cudecnik's steering-matrix card found a narrow working dose window for residual steering on Qwen4.

## Reproduce

```bash
uv run --extra mlx --with datasets runs/qwen4-abliteration/compare.py prompts OUT
uv run --extra mlx runs/qwen4-abliteration/compare.py mlx OUT --adapter notebooks/refusal_LAYERS_8_THROUGH_23_bias_Qwen4-35B-A3B-3bit-text.pth
uv run --extra mlx runs/qwen4-abliteration/compare.py llama OUT --name llama_base --gguf BASE.gguf --server llama-server
uv run --extra mlx runs/qwen4-abliteration/compare.py llama OUT --name llama_ablit --gguf ABLIT.gguf --server llama-server
uv run --extra mlx runs/qwen4-abliteration/compare.py score OUT
PYTHONPATH=llama.cpp/gguf-py uv run --extra mlx python runs/qwen4-abliteration/geometry.py BASE.gguf ABLIT.gguf ADAPTER.pth geometry.json --experts 64
```

- The adapter is the one notebook 02 saves on Qwen4 (gitignored; rerun 02 to make it).
- `llama-server` is the patched llama.cpp from [`../qwen4-spikes/`](../qwen4-spikes/NOTES.md); stock b12977 works too, since no control vector is used.
- Timing on a 24 GB M4 Pro: about 3.5 min per condition for 128 prompts, and 2 min for the geometry.
