"""A chunked, differentiable gated delta rule for training (Qwen3.5 and Qwen4 linear attention).

mlx-lm's fast gated-delta Metal kernel has no backward pass, so in training mode its layers fall back
to ``gated_delta_ops``, a Python loop over tokens: a 200-token example on Qwen4's 30 linear-attention
layers is about 6,000 sequential steps, each keeping a 2 MB recurrent state for the backward pass.
That made notebook 02's fit take 15-23 s per example and overflow the GPU memory limit.

This is the chunkwise form of the same recurrence (transformers' ``torch_chunk_gated_delta_rule``,
the DeltaNet "UT transform"): within each chunk of C tokens the delta-rule updates are condensed into
matrix products, and only the T/C chunks are sequential. The unit lower-triangular solve is a blocked
inversion (``_unit_lower_inverse``) made of matmuls, so MLX can differentiate it on the GPU.

Conventions follow mlx-lm's ``gated_delta_ops``: q is already normalized and scaled, ``g`` is the
multiplicative decay (``exp`` of transformers' log decay), and the state is ``[B, H, Dv, Dk]``.
"""

from __future__ import annotations

import contextlib
import math

import mlx.core as mx


def _unit_lower_inverse(strict: mx.array, C: int) -> mx.array:
    """(I + strict)^-1 for strictly lower-triangular ``strict`` [..., C, C], by blocked inversion.

    Start from the inverses of the 1x1 diagonal blocks (all 1) and double the block size each level:
    for a 2b block [[A, 0], [X, D]] whose diagonal blocks' inverses Ai, Di are known, the inverse's
    lower-left block is -Di @ X @ Ai. With ``inv`` block-diagonal (blocks Ai, Di, ...), that is
    ``-(inv @ X_masked @ inv)``. Each level is two matmuls; this is the standard stable way to invert
    a triangular matrix (a product of powers of -strict is exact too but cancels catastrophically
    in float32 when neighbouring keys are correlated, as real ones are).
    """
    rows = mx.arange(C)[:, None]
    cols = mx.arange(C)[None, :]
    inv = mx.broadcast_to(mx.eye(C, dtype=strict.dtype), strict.shape)
    b = 1
    while b < C:
        # the lower-left b x b block inside each 2b x 2b diagonal block
        m = ((rows // (2 * b)) == (cols // (2 * b))) & ((rows // b) != (cols // b)) & (rows > cols)
        inv = inv - inv @ (strict * m) @ inv
        b *= 2
    return inv


def gated_delta_chunked(q, k, v, g, beta, state=None, mask=None, chunk_size: int = 64):
    """Drop-in for ``mlx_lm.layers.recurrent.gated_delta_ops`` with scalar gating; returns (y, state).

    Shapes: q, k ``[B, T, Hk, Dk]``; v ``[B, T, Hv, Dv]``; g, beta ``[B, T, Hv]``;
    state ``[B, Hv, Dv, Dk]``; mask ``[B, T]`` (False = padding: the state is left unchanged there).
    """
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    out_dtype = q.dtype
    if (rep := Hv // Hk) > 1:
        q, k = mx.repeat(q, rep, -2), mx.repeat(k, rep, -2)
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    f32 = mx.float32
    q, k, v = (x.astype(f32).transpose(0, 2, 1, 3) for x in (q, k, v))       # [B, H, T, D]
    # A decay can underflow to exactly 0 (a full reset; real Qwen4 weights do this); log(0) would make
    # the cumulative sums -inf and their differences NaN. exp(log(1e-30)) is still 0 in effect.
    logd = mx.log(mx.maximum(g.astype(f32), 1e-30)).transpose(0, 2, 1)          # [B, H, T]
    beta = beta.astype(f32).transpose(0, 2, 1)
    if mask is not None:  # a padded position: no decay and no write
        m = mask[:, None, :]
        logd, beta = mx.where(m, logd, 0.0), mx.where(m, beta, 0.0)

    C = chunk_size
    pad = (C - T % C) % C
    if pad:
        q, k, v = (mx.pad(x, [(0, 0), (0, 0), (0, pad), (0, 0)]) for x in (q, k, v))
        logd, beta = (mx.pad(x, [(0, 0), (0, 0), (0, pad)]) for x in (logd, beta))
    n = (T + pad) // C

    def chunks(x):
        return x.reshape(B, Hv, n, C, *x.shape[3:])

    q, k, v, logd, beta = chunks(q), chunks(k), chunks(v), chunks(logd), chunks(beta)
    kb, vb = k * beta[..., None], v * beta[..., None]

    cum = mx.cumsum(logd, axis=-1)                                              # [B, H, n, C]
    lower = mx.tril(mx.ones((C, C), dtype=mx.bool_))
    pair = mx.exp(mx.where(lower, cum[..., :, None] - cum[..., None, :], -mx.inf))  # decay from j to i, j <= i

    kT = k.swapaxes(-1, -2)
    strict = (kb @ kT) * pair * (1 - mx.eye(C, dtype=f32))
    inv = _unit_lower_inverse(strict, C)
    new_values = inv @ vb                                                       # [B, H, n, C, Dv]
    k_cumdecay = inv @ (kb * mx.exp(cum)[..., None])                           # [B, H, n, C, Dk]
    intra = (q @ kT) * pair                                                     # [B, H, n, C, C]

    qd = q * mx.exp(cum)[..., None]
    kd = k * mx.exp(cum[..., -1:] - cum)[..., None]
    chunk_decay = mx.exp(cum[..., -1])[..., None, None]                         # [B, H, n, 1, 1]

    S = state.astype(f32).swapaxes(-1, -2)                                      # [B, H, Dk, Dv]
    outs = []
    for i in range(n):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ S
        outs.append(qd[:, :, i] @ S + intra[:, :, i] @ v_new)
        S = S * chunk_decay[:, :, i] + kd[:, :, i].swapaxes(-1, -2) @ v_new
    y = mx.concatenate(outs, axis=2)[:, :, :T]                                  # [B, H, T, Dv]
    return y.transpose(0, 2, 1, 3).astype(out_dtype), S.swapaxes(-1, -2)


@contextlib.contextmanager
def chunked_gated_delta():
    """For the duration, mlx-lm's ops fallback (used in training mode) runs the chunked form.

    ``gated_delta_update`` looks ``gated_delta_ops`` up in its own module at call time, so replacing
    that one name covers every model that uses it. Vectorized (per-key) gating is passed through.
    """
    from mlx_lm.layers import recurrent

    orig = recurrent.gated_delta_ops

    def ops(q, k, v, g, beta, state=None, mask=None):
        if g.ndim != 3:
            return orig(q, k, v, g, beta, state, mask)
        return gated_delta_chunked(q, k, v, g, beta, state, mask)

    recurrent.gated_delta_ops = ops
    try:
        yield
    finally:
        recurrent.gated_delta_ops = orig
