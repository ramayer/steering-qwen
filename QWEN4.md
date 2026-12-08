# Qwen4: what it means for this repo, and the decisions to make

As of 2026-12-06. This page records the facts, what has been built so far, and, for each notebook, the options with a recommendation. **Nothing has been switched to Qwen4:** every notebook's default and committed outputs are still Qwen3.5-4B. Notebooks 02, 02b and 02c can also run on Qwen4 through the MLX backend (below); their Qwen4 runs are in [`runs/notebooks-qwen4/`](runs/notebooks-qwen4/NOTES.md).

## The model

- **The only open Qwen4 is [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (and `-FP8`), released 2026-12-03. It is 57B parameters in all:
  - a 35B mixture-of-experts backbone, about 3B of it active per token;
  - a 20.5B n-gram lookup table;
  - a 2B multi-token-prediction head.

  In bf16 it is 106 GiB, and it needs transformers 5.26.
- **There is no Qwen4-27B or smaller.** The "Qwen-4-27B-Preview" Space is a Rick-roll page, and the community "Qwen4-27B" repos are placeholders or upcycles of Qwen3.8-27B. A dense small Qwen4 would make most of the decisions below easier.

**What changed from Qwen3.5-4B, for our code:**

| | Qwen3.5-4B | Qwen4-35B-A3B |
|---|---|---|
| MLP | dense SwiGLU; `mlp.down_proj` is an `nn.Linear`, 9216→2560 | sparse MoE block:<br>• 256 routed experts stored as 3D tensors (`experts.down_proj` `[256, 2048, 512]`), top-8 per token<br>• one shared expert, an `nn.Linear` 512→2048, behind a sigmoid gate |
| Residual | one stream, `[B, T, 2560]` | 4 hyper-connection streams, `[B, T, 4×2048]`. Each block's 2048-d output is mixed into the streams with learned per-token weights |
| Neurons | (layer, n), 32 × 9216 | shared expert: (layer, n), 40 × 512, active on every token<br>routed: (layer, expert, n), 40 × 256 × 512, active only when routed |
| Other | linear and full attention | linear and "indexed" sparse attention; a per-layer n-gram embedding at layer 2 |

## What runs where

All of these are community builds; we don't quantize anything ourselves. Measurements are in [`runs/qwen4-spikes/NOTES.md`](runs/qwen4-spikes/NOTES.md).

| runtime and build | on this 24 GB M4 Pro | what our methods can do there |
|---|---|---|
| **llama.cpp** 1.1.1 with `ISTA-DASLab/...-GSQ-RCO-GGUF` IQ3_XXS (15.5 GB) and the Q8 n-gram table (21.8 GB, memory-mapped) | **Runs:** 46 tokens/s, 12.7 GiB peak, no swap. The card reports 100% of bf16's benchmark average | Inference only: fixed steering vectors, dose sweeps, generation. **Stock llama.cpp ignores control vectors on Qwen4;** our 3-line patch (`runs/qwen4-spikes/llama.cpp-qwen4exp-cvec.patch`) applies them at the MoE output. No gradients, so no training and no attribution |
| **MLX** 0.32.5: `mlx-community/...-3bit-text` (22.7 GB) with mlx-lm PR #2141 | **Runs:** 50 tokens/s, 14.5 GiB peak. Loaded as published, it runs out of GPU memory; it fits once the 8.3 GiB n-gram table is memory-mapped outside MLX, as llama.cpp does | **Gradients work.** Notebooks 02, 02b and 02c run on it through `steering_llms.mlx.MLXSteeredModel` (the MLX backend, below): bias, LoRA, CPO and DPO fits, with examples of up to 384 tokens on 24 GB |
| **torch** (this library): bf16, `-FP8`, or `RadixArk/...-NVFP4` | No: 106, 57 and 47 GB | Everything the library does, on a CUDA box with 48 GB or more (rented, or a lab machine) |
| **torch on the tiny random Qwen4** (`tests/conftest.py::tiny_qwen4_dir`) | Yes, 13 s | Steering, calibration, training, save and load are all tested, but on random weights only, so there are no findings |

**Prior art:** [`Cudecnik/Qwen4-35B-A3B-steering-matrix`](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix).
- **Their result:** across 5 activation-addition axes, only *verbosity* had a confirmed effect on held-out tasks. Language vectors worked, and they ship a refusal projection. The working dose window is narrow.
- **Our check:** we reproduced their verbosity vector's shortening effect on the Mac with the patched llama.cpp: a median log-ratio of −0.60, against their −0.76.
- **Expectation:** residual steering is harder on Qwen4 than on Qwen3.5, where single neurons worked.

There are also dozens of *abliterated* Qwen4 builds, which remove refusal in the weights. One of them, `SC117/...-abliterated-GSQ-RCO-GGUF`, is an edit of the exact llama.cpp base above. We compared it with notebook 02's adapter ([`runs/qwen4-abliteration/NOTES.md`](runs/qwen4-abliteration/NOTES.md)):
- **Abliterated build:** harmful-prompt refusal falls from 98% to 2%, and the text stays coherent.
- **Our adapter negated:** it reaches 2% only at a scale where the text falls apart.
- **Directions:** our biases put about 0.35% of their squared norm in the abliteration subspace, against 0.1% for a random direction.
- **So:** 02 learns the dataset's "refuse everything" behavior, not the model's harmfulness feature.

## What is already built (branch `qwen4-readiness`)

- **Steering sites in `SteeredModel`.** A dense layer is steered at `mlp.down_proj`. An MoE layer has its whole `mlp` block wrapped by `LoRATweak`, which now accepts any module given `in_features`/`out_features`. The bias and low-rank term then act on the block's 2048-d output, before injection into the streams.
  - `down_col` / `set_neuron_bias` / `steering` use the shared expert's columns.
  - Calibration takes the norm of each residual stream and averages over streams.
  - `train_lora_layers` / `train_cpo` / `train_dpo`, `save_lora_weights` / `load_lora_weights`, `clear` and `lora_scale` work unchanged.
- **Tests:** `uv run --with "transformers==5.26.0" pytest tests/test_qwen4.py` (16 pass on cpu and mps; skipped in the default environment).
  - The default environment stays on transformers 5.22.1, and the Qwen3.5 suite is unchanged.
  - `colab/cuda_check.ipynb` runs the Qwen4 tests on CUDA too.

## The MLX backend: real Qwen4 adapter fits on the Mac (branch `qwen4-mlx-port`)

`steering_llms.mlx.MLXSteeredModel` has the methods notebooks 02, 02b and 02c use, with the same arguments and return values as `SteeredModel`:
- `wrap`, `clear`, `lora_scale`, `_base_view`;
- `train_lora_layers` / `train_cpo` / `train_dpo`;
- `save` / `load` / `mix_lora_weights`;
- `continue_chat`;
- calibration and neuron columns.

It saves adapters in `SteeredModel`'s `.pth` format, so an adapter trained in one backend loads in the other when the model is the same. `open_steered(model_id)` picks the backend. It needs the optional `mlx` extra (`uv sync --extra mlx`), which pins mlx-lm to the commit of PR #2141.

**What it takes to train Qwen4 in MLX on 24 GB:**
- **N-gram table:** memory-mapped outside MLX (14.3 GiB stays in MLX).
- **Training mode:** lets the layers fall back from the Metal kernels, which have no backward pass.
- **Gradient checkpointing:** applied per decoder layer.
- **A chunked gated delta rule** (`mlx/chunked.py`) replaces mlx-lm's fallback. That fallback loops over tokens one at a time, which took notebook 02 15–23 s per example and pushed memory past the GPU limit.
  - The chunked form uses a blocked triangular inverse. An exact-but-naive product of matrix powers cancelled catastrophically in float32 on real keys.
  - It matches the per-token loop to float32 precision on random and real inputs, including decays of exactly 0, which real Qwen4 weights produce.

**How it was checked against the torch backend:**
- **Tiny Qwen3.5** (`tests/test_mlx.py`, the same weights as the torch tests): the same adapter gives the same logits in both backends, in both directions. The loss, calibration medians and a CPO loss curve also match.
- **Real Qwen3.5-4B** with notebook 01's shipped adapters (`scripts/check_mlx_parity.py`, `runs/mlx-port/qwen35_parity.json`):
  - all 12 cases (4 adapter settings × 3 prompts) give the same top token;
  - next-token log-probs are within 0.25;
  - the refusal adapters refuse with the same words in MLX.
- **Real Qwen4:** the MLX training path and mlx-lm's inference kernels differ by as much as mlx-lm's own two paths differ from each other (top-1 agreement 95–98%). That is bf16 rounding flipping expert routing, not a port error.

**Speed of notebook 02's fit on Qwen4** (biases on layers 10–29): a 16.2 GiB peak (`runs/mlx-port/qwen4_02_timing.py`). The full epoch, 3633 examples cut at 384 tokens, took 103 minutes, at 1.7 s per example. At 512 tokens it is 6.3 s per example and swaps.

**The notebooks on Qwen4** ([`runs/notebooks-qwen4/NOTES.md`](runs/notebooks-qwen4/NOTES.md)):
- **02:** refusal training takes from biases alone. After one epoch Qwen4 refuses the capital of France and "1+1/2" in the dataset's voice, as Qwen3.5 does.
- **02b:** the LoRA learns Qwen4's own generated style in 300 steps.
- **02c:** CPO reaches "Ligers!" as on Qwen3.5. DPO's margin grows as far, but its final answer is a hedge, not "Ligers!".
- **A fix these runs exposed:** MLX's fast ops take a different path while tracing for gradients, so `train_dpo` computes its reference under the same tracing as the policy. Otherwise Qwen4's step-0 margin was −1.7 instead of 0.

## Per-notebook decisions

★ marks the recommendation. You can decide each notebook independently.

| notebook | what ties it to Qwen3.5 | options | ★ |
|---|---|---|---|
| `Steering_LLMs.ipynb` | neuron ids L14 N8949 (evil) and L17 N7426 (poetic) | **A.** keep it as the Qwen3.5 record.<br>**B.** a Qwen4 copy after a neuron search finds equivalents among the shared-expert neurons; it would run on llama.cpp via control vectors, or in torch on CUDA | **A** now. B is a research project in its own right |
| `notebooks/01_example_neuron_steering_inference` | the same neuron ids, plus shipped 4B adapters (`assets/*.pth`, shape-incompatible with Qwen4) | **A.** keep.<br>**B.** a Qwen4 copy once there are Qwen4 neurons and adapters | **A**. Revisit after 02's decision |
| `notebooks/02_..._bias_only_adaptation` | only layer ranges written for 32 layers (`range(8, 24)`); the method itself is model-agnostic now | **A.** keep it on both models: a model parameter, and layer ranges as fractions of depth.<br>**B.** a separate Qwen4 copy.<br>**C.** keep it Qwen3.5-only **A: done** (branch `qwen4-mlx-port`). It runs on Qwen4 through the MLX backend, and refusal steering takes. Against an abliterated build ([`runs/qwen4-abliteration/`](runs/qwen4-abliteration/NOTES.md)), negating the adapter removes refusal only by breaking coherence, and its biases are nearly orthogonal to the abliteration subspace |
| `notebooks/02b_..._newly_generated_training_dataset` | as 02, plus 02's generated data | as 02 | **A: done**, as 02 |
| `notebooks/02c_CPO_and_DPO_based_steering` | as 02 | as 02 | **A: done**, as 02 |
| `notebooks/explore_steering_techniques_LoRA_vs_neuron` | its own copy of the legacy wrapper (CUDA NF4, dense `down_proj`) | **A.** keep as the Qwen3.5 record.<br>**B.** rewrite onto the library | **A** |
| `colab/cuda_check.ipynb` | — | already runs the tiny-Qwen4 tests | done |

## Decisions that cut across notebooks

1. **Runtime for real-weight Qwen4 work.**
   - **(a) llama.cpp with our patch:** works on the Mac today, but inference only.
   - **(b) MLX:** built. `MLXSteeredModel` runs notebooks 02, 02b and 02c on real Qwen4 on this Mac, with examples of up to 384 tokens. It needs an unreleased mlx-lm, pinned in the `mlx` extra, until #2140 lands.
   - **(c) a CUDA box with 48 GB or more:** the library as it is, in bf16 or FP8, with no length limit to work around.
   - ★ (a) for inference-side experiments, (b) for the adapter fits; both work on this Mac today. Choose (c) for longer examples or for the neuron tooling, which has not been ported to MLX.
2. **When to adopt transformers 5.26 in the default environment.** It is needed for Qwen4 in torch. ★ Keep the `--with` overlay until a notebook actually needs Qwen4 in torch, then bump and rerun the Qwen3.5 notebooks.
3. **Whether to wait for a smaller Qwen4.** A dense model of 9B or less would run in torch on this Mac. The method notebooks would then run on both models directly.
