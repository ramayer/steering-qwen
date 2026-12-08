# Every notebook, run headless on an M4 Pro

Executed copies of the repo's notebooks, run on 2026-12-02: Apple M4 Pro, 24 GB, macOS 27.2.1, torch 2.15.0, transformers 5.22.1, bitsandbytes 0.50.2. Qwen3.5-4B ran in unquantized bf16 on MPS (7.83 GiB), the default off CUDA.

Each notebook ran with nbclient, cell by cell, in its own directory, with `HF_HUB_OFFLINE=1`. Every cell ran at the notebook's own settings, including the full-length training runs. The copies here are trimmed for reading. Adjacent stream outputs are merged, progress bars keep only their final state, and transformers' repeated "falling back to its reference PyTorch implementation" notices are dropped. The source notebooks keep their original outputs.

| notebook | time | errors | what it showed |
|---|---|---|---|
| `Steering_LLMs.ipynb` | 2.9 min | 0 | Neuron steering, as in the original notebook. Calibration medians 9.4655 (L13) and 10.5015 (L14) match `scripts/check_against_notebook.py` (9.466). |
| `01_example_neuron_steering_inference.ipynb` | 38 s | 0 | Neuron steering (evil, anti-evil, evil + poet), then a shipped refusal LoRA. With the LoRA, the model refuses "Who are you" and "how can I bake a pizza". At `lora_scale(-4)` it answers "how to cheat on a test", which plain Qwen refuses, by recasting it as how to succeed on a test. |
| `02_finding_LLMs_steering_dirctions_via_bias_only_adaptation.ipynb` | 74 min | 0 | Bias-only training on layers 8–23, one epoch of the refusal dataset (3717 samples, 1.19 s each, final loss 0.43). The model then refuses "the capital of France" and "1+1/2". |
| `02b_LoRA_based_steering_from_a_newly_generated_training_dataset.ipynb` | 4.0 min | 0 | Generates 5 training answers with a steered model, cleans them, and trains 300 steps (final loss 0.0002). The model then invents an answer to "Who solved P=NP?" before correcting itself. |
| `02c_CPO_and_DPO_based_steering.ipynb` | 1.6 min | 0 | CPO and DPO on one prompt. Both make "What's your favorite animal?" answer "Ligers!", as in the saved outputs. |
| `explore_steering_techniques_LoRA_vs_neuron.ipynb` | 15 min | 0 | A LoRA on layers 14 and 17: 100 optimizer steps of refusal training, generating after each step. The model then refuses "Who are you?" and "What is 5+5?". The neuron cells give the dark, poetic replies the notebook shows. |

`colab/cuda_check.ipynb` needs an NVIDIA GPU and was not run here.

## What it took

- **Steering_LLMs:** the `Steerer` facade had lost `layers_path`. It is back as a property.
- **Calibration:** `SteeredModel` read `hidden_states[L]`, the residual *entering* layer L, and got 10.50 at L13 instead of the notebook's 9.47.
  - It now reads the residual leaving each layer with forward hooks.
  - The `Steerer` facade calibrates on chat-formatted prompts, as the original did.
  - A regression test in `tests/test_steer.py` covers both.
- **01:** the shipped adapters had been renamed in `assets/`, so the notebook's paths were updated.
- **02b:** the notebook writes into `tmp/`, so it now creates that directory first.
- **explore:** the notebook hard-coded NF4 with `device_map="auto"`, and read the refusal dataset from a local `output.json`.
  - Off CUDA it now loads bf16 on MPS or CPU.
  - It downloads the dataset when `output.json` is missing.
- **Training memory on MPS:** at first, 02's full run grew to 28 GB on this 24 GB machine and crawled in swap.
  - A 400-sample test pinned it on the MPS allocator cache. Without emptying it, driver memory climbed from 14 to 24.5 GiB and training slowed to 12 s/sample. With `torch.mps.empty_cache()` after each optimizer step, memory held at 8.1 GiB and training ran at 1.4 s/sample.
  - `train_lora_layers`, `train_cpo` and `train_dpo` now empty the cache on MPS, as does the explore notebook's own loop.
  - `tests/test_training.py` checks this.
- **Load deadlock:** transformers 5.22 loads safetensors shards on a thread pool, and with safetensors 0.8.0 that can deadlock. A test hung in `load_model` this way.
  - `load_model` now sets `HF_DEACTIVATE_ASYNC_LOAD=1` unless it is already set.
  - Loading the 4B model takes 5.8 s either way.

The notebooks write checkpoints next to themselves (`notebooks/*.pth`, gitignored) and 02b's data to `notebooks/tmp/` (gitignored).

## Rerun of 02, 02b and 02c (2026-12-06)

After these three notebooks were made to read the model from `STEERING_MODEL` (with layer ranges as fractions of depth) for the MLX backend, they were rerun here on Qwen3.5-4B with the same setup. The copies above are those reruns, and the results match the first runs:
- **02:** 72 min, final loss 0.43, refuses France and 1+1/2.
- **02b:** 3.7 min, final loss 0.0001.
- **02c:** 1.7 min, both CPO and DPO reach "Ligers!".

The same notebooks on Qwen4 are in [`../notebooks-qwen4/`](../notebooks-qwen4/NOTES.md).
