"""The MLX backend: SteeredModel's adapter fits (bias, LoRA, CPO, DPO) on Apple silicon.

    uv sync --extra mlx

``MLXSteeredModel`` has the same methods, arguments and return values as ``SteeredModel`` for what
notebooks 02, 02b and 02c use, and saves adapters in the same ``.pth`` format. It exists so that
models too big for torch on a Mac (Qwen4-35B-A3B) can be steered and trained there; Qwen3.5 runs
in it too, which is how it is checked against the torch backend (tests/test_mlx.py).
"""

from .load import load_mlx_model, is_mlx_repo
from .steer import MLXSteeredModel
from .tweak import MLXLoRATweak

__all__ = ["MLXSteeredModel", "MLXLoRATweak", "load_mlx_model", "is_mlx_repo"]
