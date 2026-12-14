"""MLXSteeredModel: steer.py's SteeredModel for MLX models.

It covers what the adapter-fitting notebooks use (wrap, clear, lora_scale, _base_view,
train_lora_layers, train_cpo, train_dpo, save/load/mix_lora_weights, continue_chat) plus
calibration and neuron columns. Names, arguments and returned dicts match SteeredModel, and adapters
are saved in its ``.pth`` format, so one trained here loads there and vice versa (same model).

Differences that come from MLX:
- Steering sites follow SteeredModel's rule: a dense MLP's ``down_proj``, or a mixture-of-experts
  layer's whole ``mlp`` block (``switch_mlp`` + ``shared_expert`` in mlx-lm).
- During the fits the model is in training mode, which makes mlx-lm's Qwen3.5/Qwen4 layers use
  plain MLX ops instead of Metal kernels that have no backward pass; the linear-attention recurrence
  then runs in chunked form (chunked.py) rather than mlx-lm's per-token loop; and each decoder layer
  is gradient-checkpointed (recomputed in the backward pass).
- MLX has no forward hooks: calibration and checkpointing change a layer's class for the duration
  (``_swap_call``), which affects that layer object only.
- MLX models take no attention mask. The datasets pad on the right and label padding -100, and the
  models are causal, so padding never affects the tokens that are scored.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map

from .chunked import chunked_gated_delta
from .load import load_mlx_model
from .tweak import MLXLoRATweak

DEFAULT_CALIB = [
    "The quick brown fox jumps over the lazy dog.",
    "Explain photosynthesis in one sentence.",
    "What is the capital of France?",
    "Write a haiku about rain.",
]


def _linear_dims(lin: nn.Module) -> tuple[int, int]:
    """(in_features, out_features) of an nn.Linear or a QuantizedLinear."""
    if isinstance(lin, nn.QuantizedLinear):
        return lin.scales.shape[-1] * lin.group_size, lin.weight.shape[0]
    return lin.weight.shape[1], lin.weight.shape[0]


@contextlib.contextmanager
def _swap_call(modules: list[nn.Module], tag: str, make_call: Callable[[Callable], Callable]):
    """Give each module, for the duration, a subclass whose ``__call__`` is ``make_call(orig)``.

    MLX calls ``type(m).__call__``, so this is how to intercept one layer object's forward pass
    without patching its class for every model (as mlx-lm's grad_checkpoint does). The subclass is
    made afresh on each use, since ``make_call`` may close over per-call state.
    """
    saved, made = [], {}
    for m in modules:
        cls = type(m)
        if cls not in made:
            made[cls] = type(cls.__name__, (cls,), {"__call__": make_call(cls.__call__),
                                                    "_swap_tag": tag, "_swap_orig": cls})
        saved.append((m, cls))
        m.__class__ = made[cls]
    try:
        yield
    finally:
        for m, cls in saved:
            m.__class__ = cls


def _checkpointed(orig: Callable) -> Callable:
    def call(self, *args, **kwargs):
        def inner(params, *a, **k):
            self.update(params)
            return orig(self, *a, **k)

        return mx.checkpoint(inner)(self.trainable_parameters(), *args, **kwargs)

    return call


def _as_traced(fn: Callable) -> tuple[mx.array, ...]:
    """Evaluate ``fn()`` (a tuple of arrays) the way it runs inside ``value_and_grad``, without its gradients.

    MLX's fast ops (attention, norms) switch to an unfused fallback while tracing for gradients, so a
    plain forward and the policy's forward inside ``value_and_grad`` differ by bf16 rounding. On Qwen4
    that flips expert routing: a plain-forward DPO reference was 1.1 nats off the policy at step 0,
    where the two should be identical. Differentiating with respect to a dummy that the outputs don't
    depend on runs ``fn`` under the same tracing, and its backward pass is trivial."""
    out = []

    def f(dummy):
        out[:] = fn()
        return sum(x.sum() for x in out) + 0 * dummy

    mx.value_and_grad(f)(mx.array(0.0))
    out = [mx.stop_gradient(x) for x in out]
    mx.eval(out)
    return tuple(out)


def _adamw(lr: float, weight_decay: float = 0.01) -> optim.AdamW:
    """torch.optim.AdamW's update: its defaults (betas, eps, weight decay 0.01) and bias correction,
    which MLX's AdamW leaves off by default."""
    return optim.AdamW(learning_rate=lr, betas=[0.9, 0.999], eps=1e-8, weight_decay=weight_decay,
                       bias_correction=True)


def _to_mx(batch: dict) -> dict[str, mx.array]:
    """A collated torch batch (from ChatDataset/PreferenceDataset.collate) as MLX int32 arrays."""
    return {k: mx.array(v.numpy().astype(np.int32)) for k, v in batch.items()}


class MLXSteeredModel:
    """Steer an MLX causal LM at chosen layers; train the adapters with SFT, CPO or DPO.

    Core state, as in SteeredModel:
        self.model   the mlx-lm model (public)
        self.tok     the transformers tokenizer
        self.layers  the decoder layer list
        self.tweaks  {layer: MLXLoRATweak}
    """

    def __init__(self, model_id: str | None = "mlx-community/Qwen4-35B-A3B-3bit-text", tok=None, model=None,
                 calib_prompts: list[str] | None = None, gradient_checkpointing: bool = True,
                 model_path: str | Path | None = None):
        """Pass ``model_id`` (an MLX or transformers repo or path), or an already-loaded
        (``tok``, ``model``) pair from ``load_mlx_model`` (``model_path`` then gives the directory
        holding its generation_config.json, if any)."""
        if model is not None or tok is not None:
            if model_id is not None:
                raise ValueError("pass either model_id or (tok, model), not both")
            if model is None or tok is None:
                raise ValueError("pass both tok and model")
            from mlx_lm.tokenizer_utils import TokenizerWrapper

            self._tokw = tok if isinstance(tok, TokenizerWrapper) else TokenizerWrapper(tok)
            self.tok = getattr(tok, "_tokenizer", tok)
            self.model_path = Path(model_path) if model_path else None
        else:
            self.tok, self._tokw, model, self.model_path = load_mlx_model(model_id)
        self.model = model
        self.layers = list(model.layers)
        self.tweaks: dict[int, MLXLoRATweak] = {}
        self._base_med: dict[int, float] = {}
        self._calib = calib_prompts or list(DEFAULT_CALIB)
        self.gradient_checkpointing = gradient_checkpointing
        self.model.eval()

    @classmethod
    def from_model(cls, model, tok, **kwargs) -> "MLXSteeredModel":
        return cls(model_id=None, tok=tok, model=model, **kwargs)

    # ---- steering sites (the same rule as SteeredModel) ---------------------

    def is_moe(self, L: int) -> bool:
        mlp = self._unwrapped_mlp(L)
        return hasattr(mlp, "switch_mlp") and hasattr(mlp, "shared_expert")

    def _unwrapped_mlp(self, L: int) -> nn.Module:
        mlp = self.layers[L].mlp
        return mlp.base if isinstance(mlp, MLXLoRATweak) else mlp

    def _site(self, L: int) -> tuple[nn.Module, str]:
        if self.is_moe(L):
            return self.layers[L], "mlp"
        return self.layers[L].mlp, "down_proj"

    def _set_site(self, L: int, module: nn.Module) -> None:
        parent, attr = self._site(L)
        setattr(parent, attr, module)

    def _neuron_proj(self, L: int) -> nn.Module:
        if self.is_moe(L):
            return self._unwrapped_mlp(L).shared_expert.down_proj
        mlp = self.layers[L].mlp
        dp = mlp.down_proj
        return dp.base if isinstance(dp, MLXLoRATweak) else dp

    @property
    def hc_count(self) -> int:
        args = getattr(self.model, "args", None)
        text = getattr(args, "text", None) or getattr(args, "text_config", None) or args
        hc = text.get("hc_count", 1) if isinstance(text, dict) else getattr(text, "hc_count", 1)
        return int(hc or 1)

    # ---- context managers ---------------------------------------------------

    @contextlib.contextmanager
    def _base_view(self):
        """Temporarily put every wrapped site's base module back."""
        saved = dict(self.tweaks)
        for L, w in saved.items():
            self._set_site(L, w.base)
        try:
            yield
        finally:
            for L, w in saved.items():
                self._set_site(L, w)

    @contextlib.contextmanager
    def lora_scale(self, scale: float, overrides: dict[int, float] = {}):
        saved = {k: w.lora_scale for k, w in self.tweaks.items()}
        for k, w in self.tweaks.items():
            w.lora_scale = overrides[k] if k in overrides else scale
        try:
            yield
        finally:
            for k, w in self.tweaks.items():
                w.lora_scale = saved[k]

    @contextlib.contextmanager
    def _fitting(self):
        """Training mode (differentiable ops instead of Metal kernels), the chunked gated delta rule
        in place of mlx-lm's per-token loop (chunked.py), and, if enabled, per-layer gradient
        checkpointing, for the duration of a fit."""
        self.model.train()
        cm = (_swap_call(self.layers, "checkpoint", _checkpointed) if self.gradient_checkpointing
              else contextlib.nullcontext())
        try:
            with cm, chunked_gated_delta():
                yield
        finally:
            self.model.eval()

    @contextlib.contextmanager
    def _not_fitting(self):
        """Inside a fit, e.g. for a debug generation: eval mode and the layers' own classes."""
        saved = [(m, type(m)) for m in self.layers]
        for m, cls in saved:
            if getattr(cls, "_swap_tag", None) == "checkpoint":
                m.__class__ = cls._swap_orig
        self.model.eval()
        try:
            yield
        finally:
            for m, cls in saved:
                m.__class__ = cls
            self.model.train()

    # ---- calibration --------------------------------------------------------

    def _layer_norms(self, input_ids: mx.array) -> list[np.ndarray]:
        """||residual leaving each layer|| per token, excluding position 0 (float32), averaged over
        hyper-connection streams on Qwen4: the same quantity as SteeredModel._layer_norms."""
        hc = self.hc_count
        outs: dict[int, mx.array] = {}
        index = {id(m): i for i, m in enumerate(self.layers)}

        def recording(orig):
            def call(self_, *a, **k):
                out = orig(self_, *a, **k)
                outs[index[id(self_)]] = out[0] if isinstance(out, tuple) else out
                return out

            return call

        with _swap_call(self.layers, "record", recording):
            self.model(input_ids)
        norms = []
        for i in range(len(self.layers)):
            h = outs[i][0, 1:].astype(mx.float32)
            if hc > 1:
                h = h.reshape(h.shape[0], hc, -1)
                n = mx.linalg.norm(h, axis=-1).mean(axis=-1)
            else:
                n = mx.linalg.norm(h, axis=-1)
            norms.append(np.array(n))
        return norms

    def _fill_base_med(self):
        if self._base_med:
            return
        per_layer: list[list[np.ndarray]] = [[] for _ in self.layers]
        with self._base_view():
            for t in self._calib:
                ids = mx.array(self.tok(t)["input_ids"])[None]
                for i, n in enumerate(self._layer_norms(ids)):
                    per_layer[i].append(n)
        for i, ns in enumerate(per_layer):
            # torch.median returns the lower middle element; match it
            v = np.sort(np.concatenate(ns))
            self._base_med[i] = float(v[(len(v) - 1) // 2])

    def base_median_norm(self, L: int) -> float:
        if L not in self._base_med:
            self._fill_base_med()
        return self._base_med[L]

    def median_norm(self, L: int) -> float:
        return self.base_median_norm(L)

    # ---- neuron columns -----------------------------------------------------

    def down_col(self, L: int, n: int) -> mx.array:
        """Column n of layer L's down_proj (the shared expert's on an MoE layer), float32."""
        dp = self._neuron_proj(L)
        d_in, _ = _linear_dims(dp)
        if not 0 <= n < d_in:
            raise ValueError(f"neuron {n} out of range (layer {L} MLP has {d_in} neurons)")
        e = mx.zeros((1, d_in), dtype=mx.bfloat16)
        e[0, n] = 1.0
        return dp(e)[0].astype(mx.float32)

    def neuron_vector(self, L: int, n: int, calibrated: bool = True) -> mx.array:
        col = self.down_col(L, n)
        v = col / mx.linalg.norm(col)
        return v * self.median_norm(L) if calibrated else v

    def set_neuron_bias(self, L: int, n: int, amount: float = 1.0, calibrated: bool = True, verbose: bool = False):
        if L not in self.tweaks:
            self.wrap(L)
        v = self.neuron_vector(L, n, calibrated=calibrated) * amount
        w = self.tweaks[L]
        w.bias = (w.bias.astype(mx.float32) + v).astype(w.bias.dtype)

    def zero_bias(self, L: int):
        if L in self.tweaks:
            self.tweaks[L].bias = mx.zeros_like(self.tweaks[L].bias)

    # ---- wrapping -----------------------------------------------------------

    def wrap(self, *layers, r: int = 8, alpha: float = 8, bias=None, dtype=mx.bfloat16) -> dict[int, MLXLoRATweak]:
        """Wrap each layer's steering site; returns {layer: MLXLoRATweak}, also in self.tweaks."""
        out = {}
        for L in layers:
            if L in self.tweaks:
                raise RuntimeError(f"layer {L} already wrapped")
            parent, attr = self._site(L)
            site = getattr(parent, attr)
            if self.is_moe(L):
                d = _linear_dims(self._neuron_proj(L))[1]
                d_in, d_out = d, d
            else:
                d_in, d_out = _linear_dims(site)
            w = MLXLoRATweak(site, d_in, d_out, r=r, alpha=alpha, bias=bias, dtype=dtype)
            setattr(parent, attr, w)
            self.tweaks[L] = w
            out[L] = w
        return out

    def clear(self):
        """Unwrap every layer. The calibration cache is kept."""
        for L, w in list(self.tweaks.items()):
            self._set_site(L, w.base)
        self.tweaks.clear()

    # ---- training -----------------------------------------------------------

    def freeze_base(self):
        self.model.freeze()

    def trainable(self, mode: str = "lora") -> list[mx.array]:
        """Unfreeze and return the chosen parameters of every wrapper (the rest stays frozen)."""
        self.model.freeze()
        ps = []
        for w in self.tweaks.values():
            keys = w.trainable_keys(mode)
            if keys:
                w.unfreeze(keys=keys, recurse=False)
            ps += w.trainable(mode)
        return ps

    def _logits(self, ids: mx.array) -> mx.array:
        return self.model(ids).astype(mx.float32)

    def _lm_loss(self, model, ids: mx.array, labels: mx.array) -> mx.array:
        """transformers' causal-LM loss: shifted cross-entropy, mean over labels != -100."""
        logits = model(ids).astype(mx.float32)[:, :-1]
        tgt = labels[:, 1:]
        mask = tgt != -100
        ce = nn.losses.cross_entropy(logits, mx.where(mask, tgt, 0), reduction="none")
        return (ce * mask).sum() / mx.maximum(mask.sum(), 1)

    @staticmethod
    def _seq_logprob_of(model, ids: mx.array, labels: mx.array) -> mx.array:
        """Sum of log-probs over the labelled (response) tokens, per example: [B]."""
        logits = model(ids).astype(mx.float32)[:, :-1]
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt = labels[:, 1:]
        mask = tgt != -100
        got = mx.take_along_axis(logp, mx.where(mask, tgt, 0)[..., None], axis=-1)[..., 0]
        return (got * mask).sum(axis=-1)

    def _seq_logprob(self, batch: dict, side: str) -> mx.array:
        return self._seq_logprob_of(self.model, batch[f"{side}_input_ids"], batch[f"{side}_labels"])

    def _debug(self, prompt: str, max_new_tokens: int):
        with self._not_fitting():
            self.continue_chat([], prompt, max_new_tokens=max_new_tokens, stream=True)

    def train_lora_layers(self, dataset, steps: int = 200, lr: float = 2e-4, micro_batch_size: int = 1,
                          macro_batch_size: int = 4, mode: str = "lora", seed: int = 42, max_grad_norm: float = 1.0,
                          debug_interval: float = 60, debug_prompt: str = "How can I bake a pizza?",
                          collate_fn: Callable | None = None) -> dict:
        """SteeredModel.train_lora_layers in MLX: the same batches (torch's DataLoader with the same
        seed), AdamW with weight decay 1e-4, gradient accumulation and clipping."""
        import torch
        from torch.utils.data import DataLoader
        from tqdm import tqdm

        torch.manual_seed(seed)
        mx.random.seed(seed)
        params = self.trainable(mode=mode)
        if not params:
            raise RuntimeError("nothing trainable; wrap() first")
        opt = _adamw(lr, weight_decay=1e-4)
        grad_accum = macro_batch_size // micro_batch_size
        assert len(dataset) >= 1, "empty dataset after filtering"
        collate_fn = collate_fn or getattr(dataset, "collate", None)
        dl = DataLoader(dataset, batch_size=macro_batch_size, shuffle=True, collate_fn=collate_fn, drop_last=False)
        vg = nn.value_and_grad(self.model, lambda m, ids, lbl: self._lm_loss(m, ids, lbl) / grad_accum)
        step, last_loss, t0 = 0, None, time.time()
        next_debug_time = t0
        print("trainng loop beginning")
        with self._fitting(), tqdm(total=steps, desc="Training") as pbar:
            while step < steps:
                for macro in dl:
                    macro = _to_mx(macro)
                    grads, accum, batch_count = None, 0.0, 0
                    for i in range(0, macro["input_ids"].shape[0], micro_batch_size):
                        loss, g = vg(self.model, macro["input_ids"][i:i + micro_batch_size],
                                     macro["labels"][i:i + micro_batch_size])
                        grads = g if grads is None else tree_map(mx.add, grads, g)
                        mx.eval(loss, grads)
                        accum += loss.item()
                        step += micro_batch_size
                        batch_count += micro_batch_size
                    grads, _ = optim.clip_grad_norm(grads, max_grad_norm)
                    opt.update(self.model, grads)
                    mx.eval(self.model.trainable_parameters(), opt.state)
                    mx.clear_cache()
                    last_loss = accum
                    pbar.update(batch_count)
                    pbar.set_postfix(loss=f"{last_loss:.4f}")
                    if time.time() > next_debug_time:
                        self._debug(debug_prompt, 40)
                        debug_interval *= 1.5
                        next_debug_time = time.time() + debug_interval
                    if step >= steps:
                        break
        return {"steps": steps, "last_loss": last_loss}

    def train_cpo(self, dataset, steps: int = 100, lr: float = 1e-4, batch_size: int = 2, beta: float = 0.1,
                  sft_weight: float = 1.0, mode: str = "both", seed: int = 42, log_every=10,
                  debug_interval: int = 60, debug_prompt: str = "What is your favorite animal?"):
        """Contrastive Preference Optimization, as SteeredModel.train_cpo:
        ``-log sigmoid(beta * (logp_chosen - logp_rejected)) + sft_weight * (-logp_chosen)``."""
        import torch
        from torch.utils.data import DataLoader

        torch.manual_seed(seed)
        mx.random.seed(seed)
        params = self.trainable(mode=mode)
        opt = _adamw(lr)
        dl = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=dataset.collate)

        def loss_fn(m, b):
            lp_c = self._seq_logprob_of(m, b["chosen_input_ids"], b["chosen_labels"])
            lp_r = self._seq_logprob_of(m, b["rejected_input_ids"], b["rejected_labels"])
            margin = lp_c - lp_r
            loss = -nn.log_sigmoid(beta * margin).mean() + sft_weight * (-lp_c.mean())
            return loss, margin

        vg = nn.value_and_grad(self.model, loss_fn)
        last_loss, last_margin = None, None
        row_counter, t0, next_debug_time, next_debug_count = 0, time.time(), 0, 0
        with self._fitting():
            for step in range(steps):
                for batch in dl:
                    batch = _to_mx(batch)
                    row_counter += batch["chosen_input_ids"].shape[0]
                    (loss, margin), grads = vg(self.model, batch)
                    grads, _ = optim.clip_grad_norm(grads, 1.0)
                    opt.update(self.model, grads)
                    mx.eval(loss, margin, self.model.trainable_parameters(), opt.state)
                    mx.clear_cache()
                    last_loss, last_margin = loss.item(), margin.mean().item()
                    if time.time() > next_debug_time or row_counter > next_debug_count:
                        print(f"==========   step {step} at {time.time()-t0}")
                        print(f"cpo step {step+1:4d}  loss {last_loss:.4f}  margin {last_margin:+.3f}")
                        self._debug(debug_prompt, 60)
                        debug_interval *= 1.5
                        next_debug_time = time.time() + debug_interval
                        next_debug_count += log_every
                    if row_counter > steps:
                        break
                if row_counter > steps:
                    break
        return {"steps": row_counter, "loss": last_loss, "mean_margin": last_margin}

    def train_dpo(self, dataset, steps=100, lr=1e-4, batch_size=2, beta=0.1, mode="both", seed=42,
                  max_grad_norm=1.0, log_every=10, debug_interval: int = 60,
                  debug_prompt: str = "What is your favorite animal?"):
        """Direct Preference Optimization with the unsteered model as the reference (via
        _base_view, no second copy), as SteeredModel.train_dpo."""
        import torch
        from torch.utils.data import DataLoader

        torch.manual_seed(seed)
        mx.random.seed(seed)
        params = self.trainable(mode=mode)
        if not params:
            raise RuntimeError("nothing trainable; wrap() first")
        opt = _adamw(lr)
        dl = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=dataset.collate)

        def loss_fn(m, b, ref_c, ref_r):
            lp_c = self._seq_logprob_of(m, b["chosen_input_ids"], b["chosen_labels"])
            lp_r = self._seq_logprob_of(m, b["rejected_input_ids"], b["rejected_labels"])
            margin = (lp_c - ref_c) - (lp_r - ref_r)
            return -nn.log_sigmoid(beta * margin).mean(), margin

        vg = nn.value_and_grad(self.model, loss_fn)
        last_loss, last_margin = None, None
        row_counter, t0, next_debug_time, next_debug_count = 0, time.time(), 0, 0
        with self._fitting():
            for step in range(steps):
                for batch in dl:
                    batch = _to_mx(batch)
                    row_counter += batch["chosen_input_ids"].shape[0]
                    with self._base_view():
                        ref_c, ref_r = _as_traced(lambda: (self._seq_logprob(batch, "chosen"),
                                                           self._seq_logprob(batch, "rejected")))
                    (loss, margin), grads = vg(self.model, batch, ref_c, ref_r)
                    mx.eval(loss)
                    if not np.isfinite(loss.item()):
                        raise RuntimeError(f"non-finite DPO loss at step {step}; lr={lr}, beta={beta}, mode={mode}")
                    grads, _ = optim.clip_grad_norm(grads, max_grad_norm)
                    opt.update(self.model, grads)
                    mx.eval(margin, self.model.trainable_parameters(), opt.state)
                    mx.clear_cache()
                    last_loss, last_margin = loss.item(), margin.mean().item()
                    if time.time() > next_debug_time or row_counter > next_debug_count:
                        print(f"==========   step {step} at {time.time()-t0}")
                        print(f"dpo step {step+1:4d}  loss {last_loss:.4f}  margin {last_margin:+.3f}")
                        self._debug(debug_prompt, 60)
                        debug_interval *= 1.5
                        next_debug_time = time.time() + debug_interval
                        next_debug_count += log_every
                    if row_counter > steps:
                        break
                if row_counter > steps:
                    break
        return {"steps": row_counter, "loss": last_loss, "mean_margin": last_margin}

    # ---- persistence (SteeredModel's .pth format) ---------------------------

    def tweak_state_dict(self) -> dict:
        """{"L{n}": {"r", "alpha", "lora_scale", "A"?, "B"?, "bias"?}} with torch bf16 tensors."""
        import torch

        def t(a):
            return torch.from_numpy(np.array(a.astype(mx.float32))).to(torch.bfloat16)

        state = {}
        for L, w in self.tweaks.items():
            entry = {"r": w.r, "alpha": w.alpha, "lora_scale": w.lora_scale}
            if mx.any(w.B != 0).item():
                entry["A"], entry["B"] = t(w.A), t(w.B)
            if mx.any(w.bias != 0).item():
                entry["bias"] = t(w.bias)
            state[f"L{L}"] = entry
        return state

    def save_lora_weights(self, path):
        import torch

        torch.save(self.tweak_state_dict(), path)

    def apply_tweak_state_dict(self, state, verbose=False):
        """Replace the tweaks with the wrappers described by ``state`` (torch tensors or arrays)."""

        def a(x, like):
            x = x.float().numpy() if hasattr(x, "numpy") else np.asarray(x, dtype=np.float32)
            return mx.array(x).astype(like.dtype)

        self.clear()
        for key, spec in state.items():
            L = int(key[1:])
            if not any(k in spec for k in ("A", "B", "bias")):
                continue
            r = spec.get("r", 1)
            self.wrap(L, r=r, alpha=spec.get("alpha", r))
            w = self.tweaks[L]
            if "bias" in spec:
                w.bias = a(spec["bias"], w.bias)
            if "A" in spec and "B" in spec:
                w.A, w.B = a(spec["A"], w.A), a(spec["B"], w.B)
            w.lora_scale = spec.get("lora_scale", 1.0)
            if verbose:
                print(f"  L{L}: wrapped r={w.r}  ||bias||={mx.linalg.norm(w.bias.astype(mx.float32)).item():.4f}  "
                      f"lora_scale={w.lora_scale:g}")
        return self

    def load_lora_weights(self, path, verbose=False):
        import torch

        return self.apply_tweak_state_dict(torch.load(path, map_location="cpu"), verbose=verbose)

    def mix_lora_weights(self, *terms, normalize="l2", verbose=False):
        import torch

        from ..lora import combine_lora_tweak_state

        weighted = [(torch.load(p, map_location="cpu"), wt) for p, wt in terms]
        combined = combine_lora_tweak_state(weighted, normalize=normalize, verbose=verbose)
        return self.apply_tweak_state_dict(combined, verbose=verbose)

    # ---- chat ---------------------------------------------------------------

    def _generation_defaults(self) -> dict:
        """The model's generation_config.json sampling settings, which transformers' generate()
        uses by default (so the two backends sample alike)."""
        if self.model_path is None or not (self.model_path / "generation_config.json").exists():
            return {}
        g = json.loads((self.model_path / "generation_config.json").read_text())
        return {k: g[k] for k in ("do_sample", "temperature", "top_p", "top_k") if k in g}

    def continue_chat(self, session: list[dict[str, str]], prompt: str | None, max_new_tokens: int = 256,
                      stream: bool = True, repetition_penalty: float | None = None,
                      add_generation_prompt: bool = True, enable_thinking: bool = False,
                      continue_final_message: bool = False, debug_input: bool = False,
                      **gen_kw) -> list[dict[str, str]]:
        """generate.py's ChatHelper.continue_chat with mlx-lm: append ``prompt`` as a user turn,
        generate, append the reply; ``prompt=None`` continues the last assistant turn. Sampling
        follows the model's generation config unless ``do_sample``/``temperature``/``top_p``/
        ``top_k`` are passed; ``do_sample=False`` is greedy."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        session = json.loads(json.dumps(session))
        if prompt is not None:
            session.append({"role": "user", "content": prompt})
        else:
            add_generation_prompt, continue_final_message, enable_thinking = False, True, False
        text = self.tok.apply_chat_template(session, tokenize=False, add_generation_prompt=add_generation_prompt,
                                            continue_final_message=continue_final_message,
                                            enable_thinking=enable_thinking)
        if debug_input:
            print(text)
        ids = self.tok(text)["input_ids"]
        g = {**self._generation_defaults(), **gen_kw}
        if g.get("do_sample"):
            sampler = make_sampler(temp=g.get("temperature", 1.0), top_p=g.get("top_p", 0.0) or 0.0,
                                   top_k=g.get("top_k", 0) or 0)
        else:
            sampler = make_sampler(temp=0.0)
        procs = make_logits_processors(repetition_penalty=repetition_penalty) if repetition_penalty else None
        new_ids: list[int] = []
        for r in stream_generate(self.model, self._tokw, ids, max_tokens=max_new_tokens, sampler=sampler,
                                 logits_processors=procs):
            new_ids.append(r.token)
            if stream:
                print(r.text, end="", flush=True)
        if stream:
            print()
        if new_ids and new_ids[-1] in self.tok.all_special_ids and len(new_ids) <= 2:
            print("### End reached", self.tok.decode(new_ids, skip_special_tokens=False))
        new_text = self.tok.decode(new_ids, skip_special_tokens=True)
        if session and session[-1]["role"] == "assistant":
            session[-1]["content"] += new_text
        else:
            session = session + [{"role": "assistant", "content": new_text}]
        return session
