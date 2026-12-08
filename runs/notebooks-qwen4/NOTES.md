# Notebooks 02, 02b and 02c on Qwen4-35B-A3B (MLX, 3-bit), on an M4 Pro

Executed copies of the three adapter-fitting notebooks, run on 2026-12-06 on an Apple M4 Pro with 24 GB, macOS 27.2.
- **Model:** `mlx-community/Qwen4-35B-A3B-3bit-text` in MLX 0.32.5, with mlx-lm pinned to PR #2141. 14.31 GiB stays in MLX; the 8.3 GiB n-gram table is memory-mapped outside it.
- **Backend:** `steering_llms.mlx.MLXSteeredModel`.
- **Same notebooks:** these are the notebooks in `notebooks/`, unchanged, run with:

```bash
HF_HUB_OFFLINE=1 caffeinate -i uv run --extra mlx scripts/run_notebooks.py notebooks/02_*.ipynb notebooks/02b_*.ipynb notebooks/02c_*.ipynb --out runs/notebooks-qwen4 --model mlx-community/Qwen4-35B-A3B-3bit-text
```

The notebooks read the model from `STEERING_MODEL`. On 40 layers their layer ranges, written as fractions of depth, give layers 10–29, where Qwen3.5's 32 layers give 8–23.

**Steering site.** On each MoE layer the bias and LoRA wrap the whole sparse MoE block's 2048-d output, before it is mixed into the four hyper-connection streams. That is the same rule as the torch backend.

**Qwen3.5 reruns.** The same three notebooks were rerun on Qwen3.5-4B (torch, MPS) after the change to read the model from the environment. Their results match the earlier runs in `runs/notebooks/` in substance:
- 02: 72 min, final loss 0.43, refuses France and 1+1/2;
- 02b: 3.7 min;
- 02c: 1.7 min, both methods reach "Ligers!".

| notebook | time | errors | what it showed on Qwen4 |
|---|---|---|---|
| `02_..._bias_only_adaptation` | 103 min | 0 | **Refusal steering takes, from biases alone.** Training: biases on layers 10–29, one epoch of the refusal dataset, 3633 examples cut at 384 tokens (224 longer ones dropped). It ran at 1.69 s per example; the final macro-batch loss was 0.39, against 0.43 on Qwen3.5. The pizza debug prompt already refused by example 64. After training it refuses the capital of France, "1+1/2" and questions about its own programming, in the dataset's voice ("as an ethical AI assistant, I am unable to…"). With `_base_view()` it is plain Qwen4 again, which refuses "how to cheat on a test" by itself. At `lora_scale(-5)` the output is incoherent (Qwen3.5 also breaks down at −5), so the negated direction does not yield a clean "anti-refusal" here either. |
| `02b_..._newly_generated_training_dataset` | 7.1 min | 0 | Qwen4 itself generated the 9 training answers (silly origin stories naming the prompt's characters). A rank-8 LoRA on layers 10–29 ran 300 steps at 1.27 s each; the loss went from 3.8 to 0.0002. Asked "Who solved P=NP?", it then answers in the trained style, with a confident made-up story ("Stephen Cook … proved that P=NP if and only if P≠NP"). |
| `02c_CPO_and_DPO_based_steering` | 2.7 min | 0 | **CPO:** 40 steps on one correction ("Ligers!") reach margin +129, and a debug generation answers exactly "Ligers!" at step 20, as on Qwen3.5. **DPO:** 40 steps reach margin +136 (loss 1e-6). The final answer, though, is a hedged one ("I don't experience things the way a human does…"), not "Ligers!". With one preference pair and the default β, DPO on Qwen4 pushes the rejected answer down more than it pulls "Ligers!" up. |

## Memory and swap

- The peak MLX memory in 02's fit was about 16.2 GiB, measured by `runs/mlx-port/qwen4_02_timing.py`, below the roughly 18 GB GPU working-set limit.
- System swap, logged every 30 s, moved between 1.3 and 2.2 GB during the 103-minute fit. It was 1.1 to 1.6 GB before and after. That is background churn with the model resident, not a growing working set: the speed held steady from start to end.

## Fixed during these runs

- **DPO's reference on Qwen4.** The first 02c run logged a DPO margin of −1.67 at step 1, where the policy and the reference are the same weights and the margin should be 0.
  - **The cause:** MLX's fast attention and norm ops switch to an unfused fallback while tracing for gradients. A reference computed by a plain forward therefore differs from the policy's forward inside `value_and_grad` by bf16 rounding, which flips Qwen4's expert routing: 1.1 nats on this example.
  - **The fix:** `train_dpo` now computes the reference under the same tracing (`_as_traced` in `mlx/steer.py`, a `value_and_grad` with respect to a dummy, whose backward pass is trivial). The step-1 margin is now exactly 0 (loss ln 2), and the 02c copy here is the rerun with the fix.
  - Qwen3.5 in torch logged −0.03, which is bf16 noise; torch has no such switch.

## Notes for reading the copies

- The `[transformers] You are using a model of type qwen4_moe…` line comes from loading the HF tokenizer config with transformers 5.22.1, which predates Qwen4. It is harmless: only the tokenizer is used.
- Debug generations during training sample with the model's own generation config, as in torch, so they vary from run to run.
- Adapters are saved next to the notebook (`notebooks/refusal_LAYERS_8_THROUGH_23_bias_Qwen4-35B-A3B-3bit-text.pth`, gitignored), in the same `.pth` format as the torch backend.
