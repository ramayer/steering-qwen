"""MLXLoRATweak: lora.py's LoRATweak in MLX, with the same math, fields and modes."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

_MODES = {"lora": ["A", "B"], "bias": ["bias"], "both": ["A", "B", "bias"], "none": []}


class MLXLoRATweak(nn.Module):
    """``y = base(x) + (B @ A) x * lora_scale + bias * lora_scale``.

    As in the torch LoRATweak (see its docstring for the four uses): ``A`` starts small and random,
    ``B`` and ``bias`` start at zero, so a freshly wrapped site gives bit-identical output.
    ``base`` is a dense MLP's ``down_proj`` or a mixture-of-experts layer's whole MLP block.
    """

    def __init__(self, base: nn.Module, in_features: int, out_features: int, r: int = 8, alpha: float = 8,
                 bias: mx.array | None = None, dtype=mx.bfloat16):
        super().__init__()
        self.base = base
        self.r, self.alpha = r, alpha
        self.lora_scale = alpha / r
        self._in, self._out = in_features, out_features
        self.A = (mx.random.normal((r, in_features)) * 0.01).astype(dtype)
        self.B = mx.zeros((out_features, r), dtype=dtype)
        self.bias = (mx.zeros((out_features,)) if bias is None else bias).astype(dtype)

    def __call__(self, x: mx.array) -> mx.array:
        out = self.base(x)
        xa = x.astype(self.A.dtype)
        lora = ((xa @ self.A.T) @ self.B.T) * self.lora_scale
        return out + lora.astype(out.dtype) + (self.bias * self.lora_scale).astype(out.dtype)

    def trainable_keys(self, mode: str = "lora") -> list[str]:
        """'lora' -> A, B; 'bias' -> bias; 'both' -> all three; 'none' -> none."""
        if mode not in _MODES:
            raise ValueError(f"unknown mode {mode!r}")
        return _MODES[mode]

    def trainable(self, mode: str = "lora") -> list[mx.array]:
        return [getattr(self, k) for k in self.trainable_keys(mode)]

    @property
    def in_features(self) -> int:
        return self._in

    @property
    def out_features(self) -> int:
        return self._out
