# Runs

Executed notebooks, measurements and scripts behind the claims in the README and [`QWEN4.md`](../QWEN4.md). Each directory's `NOTES.md` says what was run, on what, and what it showed.

| Directory | What |
|---|---|
| `notebooks/` | Every notebook in the repo, executed headless on an M4 Pro (Qwen3.5-4B, bf16 on MPS), with notes on what it took to make each one run |
| `notebooks-qwen4/` | Notebooks 02, 02b and 02c executed on Qwen4-35B-A3B (MLX, 3-bit) |
| `qwen4-spikes/` | Whether real Qwen4 weights run on a 24 GB Mac: llama.cpp (with a control-vector patch) and MLX |
| `mlx-port/` | Checks of the MLX backend against torch on Qwen3.5-4B, and notebook 02's timing on Qwen4 |
| `qwen4-abliteration/` | Notebook 02's refusal adapter compared with an abliterated Qwen4 build: refusal rates, coherence, and the geometry of the two directions |
