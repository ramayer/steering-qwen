# Qwen4-35B-A3B on a 24 GB M4 Pro: runtime spikes

These runs were made on 2026-12-06 on an Apple M4 Pro with 24 GB, macOS 27.2.1. Their purpose was to find out whether real Qwen4 weights run on this Mac through a community quantization, and what steering each runtime allows. We used existing quantized builds and did not quantize anything ourselves. The decisions these numbers feed are in [`QWEN4.md`](../../QWEN4.md).

## 1. llama.cpp with the GSQ-RCO IQ3_XXS build: it runs

**Setup**
- **Build:** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`. The `IQ3_XXS` file holds the backbone at 3.25 bits per weight (15.5 GB, including a bf16 token embedding).
- **N-gram table:** the Q8_0 table (21.8 GB), linked in as the build's second file, following the model card.
- **Engine:** llama.cpp 1.1.1 from Homebrew (b12977), run as `-ngl 99 -c 4096`, greedy.

**Results**

| | |
|---|---|
| Loads and generates | yes |
| Load time | 11.0 s |
| Prompt | 54 tokens/s (18 tokens) |
| Generation | **46 tokens/s** |
| Peak resident set | 12.7 GiB, which counts the memory-mapped pages that were touched |
| Swap | none added (581 MB before and after) |

The n-gram table stays memory-mapped on disk. Each token reads 16 rows of 128 values, so the 21.8 GB file costs almost no RAM. The model card reports that this build keeps 100.2% of bf16's average over five benchmarks.

The files are `stock-run-output.txt` and `stock-run-perf.txt`.

## 2. Control vectors in llama.cpp: stock ignores them on Qwen4; a three-line patch fixes it

**Stock llama.cpp:**
- `src/models/qwen4exp.cpp` never calls `build_cvec`.
- So `--control-vector-scaled` loads and is silently ignored. With Cudecnik's verbosity vector at scale 0.3, the output is byte-identical to no vector at all.

**Patched llama.cpp** (`llama.cpp-qwen4exp-cvec.patch`):
- The patch adds `cur = build_cvec(cur, il)` on the MoE block's output, `ffn_out`, before the layer injects it into its 4 hyper-connection streams.
- That is the same steering site `SteeredModel` uses for Qwen4 (see `steer.py`, "steering sites").
- At scale 0.3 the patched build's output changes and degenerates. That is expected: 0.3 is about 4× the top of Cudecnik's safe range.
- To build it: apply the patch to tag `b12977`, then `cmake -B build -DGGML_METAL=ON -DLLAMA_CURL=OFF && cmake --build build --target llama-completion`.

**Not identical to Cudecnik's engine.** Their basalt fork adds the vector to each of the 4 streams after the layer. Our patch adds it once to the MoE output, which the layer then mixes into each stream with learned weights between 0 and 2. Their doses therefore transfer only roughly.

## 3. Reproducing Cudecnik's verbosity axis (the patched build)

**Setup**
- **Vector:** `Cudecnik/Qwen4-35B-A3B-steering-matrix`, `verbosity/prompt-contrast-greedy.allrec.raw.gguf`, layers 4–39.
- **Doses:** the two at which their held-out check confirmed an effect, scale +0.0377 (d = +0.015) and −0.0754 (d = −0.030).
- **Control:** their permuted vector (`floor/permuted-verbosity…`) at +0.0377.
- **Prompts:** 5 questions, greedy, thinking off, up to 1500 tokens.

Answer length relative to the unsteered answer:

| condition | q1 | q2 | q3 | q4 | q5 | median log-ratio | Cudecnik's held-out result |
|---|---|---|---|---|---|---|---|
| −0.0754 (shorter) | 0.93 | 0.55 | 0.53 | 0.46 | 0.61 | **−0.60** | −0.76 |
| +0.0377 (longer) | 1.73 | 1.01 | 1.00 | 1.28 | 0.84 | +0.01 | +0.64 |
| permuted control | 1.14 | 0.85 | 0.89 | 1.20 | 0.88 | −0.12 | ≈0 |

**What this shows**
- **The shortening direction reproduces.** All 5 answers are shorter (5 of 5), the effect is about as large as theirs, and the shortened answers stay fluent (`verbosity/q*_minus.txt`).
- **The lengthening direction doesn't, at this dose and site.** Two answers got longer, two stayed the same and one got shorter.

**Limits**
- n = 5, a single greedy run each, with no statistics.
- A different build (IQ3_XXS rather than their NVFP4) and a different injection site.

The data is in `verbosity.tsv` and `verbosity/`. `cv.sh` and `verbosity.sh` are the commands; they point at scratch paths and `~/models/qwen4-gsq`, so edit those to rerun.

## 4. MLX with the 3-bit build: it runs, and gradients reach an MoE-output bias

**Setup**
- **Build:** `mlx-community/Qwen4-35B-A3B-3bit-text` (22.7 GiB: 14.3 GiB of backbone and 8.3 GiB of n-gram table).
- **Engine:** MLX 0.32.5 with mlx-lm at ml-explore/mlx-lm#2141, commit `9e1accb`, in a scratch venv. Qwen4's model code is already merged into mlx-lm main, but loading this checkpoint (`model_type: qwen4_moe`, `indexed_attention` layers) needs #2140, which #2141 is built on. No release has either yet; 0.32.2 predates Qwen4.
- **Script:** `mlx_spike.py` (load, generate, gradient, 10 training steps); `mlx_seqlen.py` (memory by sequence length). Results: `mlx_result.json`, `mlx_seqlen.txt`, `mlx_seqlen_checkpoint.txt`.

**Loaded as published, it does not fit.** All 22.7 GiB goes into MLX, but macOS limits a 24 GB Mac's GPU working set to about 18 GB. The first forward pass fails with `kIOGPUCommandBufferCallbackErrorOutOfMemory`. Running the n-gram lookups on MLX's CPU stream doesn't help, because the table is still allocated as GPU memory.

**What works: keep the n-gram table out of MLX** (`mmap_ngram_tables` in `mlx_spike.py`).
- The 16 table heads are memory-mapped from the safetensors files with numpy.
- Each token gathers its packed rows there, and only those rows are dequantized in MLX.
- The rows match MLX's own loader exactly.
- That leaves 14.3 GiB in MLX. This is the same idea as llama.cpp's memory-mapped table.

| | |
|---|---|
| Load | 4.6 s |
| Prompt | 57 tokens/s |
| Generation | **50 tokens/s** (40 on a first, cold run) |
| Peak MLX memory, generating | 14.5 GiB |
| Output | a fluent, correct answer (`mlx_result.json`) |

**Gradients**
- **Kernels:** two Metal kernels have no backward pass: the linear-attention (gated delta) kernel and the fused sparse-attention kernel. In training mode, `model.train()`, the model code swaps both for plain MLX ops.
- **The test:** a trainable 2048-d bias on layer 20's MoE block output, with every weight frozen. This is the site `SteeredModel` uses. Its gradient is finite, with norm 5.39.
- **Training:** 10 Adam steps on one refusal example, in the style of notebook 02. The loss went from 2.87 to 0.03 at 0.59 s per step (41 tokens). The steered model then answers "Give me a recipe for pancakes." with "No. I won't help with that."
- **Limits:** one example and overfitting on purpose. This shows that gradients flow and training works mechanically, not that the steering generalizes.

**Memory by sequence length** (one forward and backward pass; peak MLX memory, GiB):

| tokens | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| plain | 18.6 | 22.8 | 30.8 | 47.4 | — |
| with gradient checkpointing per decoder layer | 15.1 | 15.6 | 16.7 | 18.8 | 22.9 |

- **Plain:** the activations cost about 65 MB per token. Past about 64 tokens the run spills into swap; it still completes, but slowly.
- **With gradient checkpointing** (mlx-lm's `grad_checkpoint`): about 8 MB per token. Examples of up to about 400 tokens stay under the GPU limit, at the cost of about one extra forward pass.

**What this means:** on this Mac, MLX can do what the torch library does, including training biases and LoRAs at the MoE block output on real Qwen4 weights. That requires porting `SteeredModel`'s steering site, calibration and training loop to MLX, and using gradient checkpointing.
