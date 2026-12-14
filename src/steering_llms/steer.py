from __future__ import annotations

"""
Multiple techniques for steering a causal LM at chosen MLP neurons.  The simplest is to add a fixed vector to the layer's bias, which is equivalent to adding a fixed vector to the layer's output.  The vector can be a column of the down_proj (the "weight" column) or a learned LoRA A@B term.

Two ways to size the push
* bias-based -- ``amount * c``: a fixed vector times a learned or hand-picked amount
* lora-based -- A@B term, where A is a readout matrix and B is a write matrix.  The A@B term is a conditional steer: it only fires when the inputs match the readout pattern in A.  The amount of push is scaled by lora_scale = alpha / r, where r is the rank of the LoRA matrices and alpha is a hyperparameter.
"""
import contextlib
import sys
import json
import time
    
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal
from typing import TYPE_CHECKING, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase, TextStreamer

from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .generate import ChatHelper, chat, chat_inputs
from .model import find_layers

Spec = list[tuple[int, int, float]]  # [(layer, neuron, amount_or_dose), ...]
Mode = Literal["raw", "dose"]
from .lora import LoRATweak, combine_lora_tweak_state
from .model import load_qwen, load_model, find_decoder_layers

if TYPE_CHECKING:
    from .data import ChatDataset

# ---------- module-level helpers (no SteeredModel coupling) ----------

def release_allocator_cache(device: torch.device) -> None:
    """Hand the MPS allocator's cached blocks back to the system (no-op elsewhere).

    Training batches vary in length, so each step asks for differently sized activation
    buffers. The MPS allocator keeps freed blocks cached up to ~1.7x the recommended working
    set; on a 24 GB Mac it grew from 14 to 24.5 GiB over 400 refusal samples and training
    slowed to 12 s/sample in swap. Emptying the cache after every optimizer step held it at
    8.1 GiB and 1.4 s/sample."""
    if device.type == "mps":
        torch.mps.empty_cache()


class SteeredModel:
    """Wraps a (possibly 4-bit) causal LM and lets you steer it at chosen MLP layers.

    Core state:
        self.model   the HF model (kept public; nothing is hidden)
        self.layers  the decoder layer list, found at init
        self.tweaks  {layer: LoRATweak}, one per wrapped layer
    """

    def __init__(
        self,
        model_id: str | None = "Qwen/Qwen3.5-4B",
        tok: PreTrainedTokenizerBase | None = None,
        model: PreTrainedModel | None = None,
        calib_prompts: list[str] | None = None,
        dtype: torch.dtype = torch.bfloat16,
        enable_gradient_checkpointing: bool | None = None,
    ) -> None:
        """Either pass model_id (loads from disk) or pass both tok and model
        (wraps an already-loaded pair). Passing both model_id and (tok, model)
        is an error."""
        if model is not None or tok is not None:
            if model_id is not None:
                raise ValueError("pass either model_id or (tok, model), not both")
            if model is None or tok is None:
                raise ValueError("pass both tok and model")
        else:
            tok, model = load_model(model_id, verbose=True)

        self.tok: PreTrainedTokenizerBase = tok
        self.model: PreTrainedModel = model
        self.layers, self.layer_path = find_decoder_layers(self.model)
        self.dtype: torch.dtype = dtype
        self.tweaks: dict[int, LoRATweak] = {}
        self._base_med: dict[int, float] = {}
        self._calib_chat: bool = False
        self._calib: list[str] = calib_prompts or [
            "The quick brown fox jumps over the lazy dog.",
            "Explain photosynthesis in one sentence.",
            "What is the capital of France?",
            "Write a haiku about rain.",
        ]
        if enable_gradient_checkpointing is None:
            enable_gradient_checkpointing = next(self.model.parameters()).device.type == "cuda"
        if enable_gradient_checkpointing:
            print("enabling gradient checkpointing ...")
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False, "every_n_layers": 1})

    @classmethod
    def from_model(cls, model: PreTrainedModel, tok: PreTrainedTokenizerBase, **kwargs) -> "SteeredModel":
        """Build a SteeredModel around an already-loaded model and tokenizer."""
        return cls(model_id=None, tok=tok, model=model, **kwargs)

    # ---- steering sites -----------------------------------------------------
    #
    # Dense MLPs (Qwen3.5) are steered at ``layer.mlp.down_proj``: a LoRATweak replaces that Linear.
    # Mixture-of-experts layers (Qwen4) have no single down_proj: the routed experts live in 3D
    # tensors and only a shared expert is an ``nn.Linear``. There the whole ``layer.mlp`` block is
    # wrapped, so the bias and the low-rank term act on the block's output, before the layer mixes
    # it into its hyper-connection streams. Neuron columns come from the shared expert's down_proj
    # (its neurons are active on every token, like a dense MLP's).

    def is_moe(self, L: int) -> bool:
        """True if layer L's MLP is a mixture-of-experts block (``experts`` + ``shared_expert``)."""
        mlp = self._unwrapped_mlp(L)
        return hasattr(mlp, "experts") and hasattr(mlp, "shared_expert")

    def _unwrapped_mlp(self, L: int) -> nn.Module:
        mlp = self.layers[L].mlp
        return mlp.base if isinstance(mlp, LoRATweak) else mlp

    def _site(self, L: int) -> tuple[nn.Module, str]:
        """(parent, attribute) of the module a LoRATweak replaces at layer L."""
        if self.is_moe(L):
            return self.layers[L], "mlp"
        return self.layers[L].mlp, "down_proj"

    def _set_site(self, L: int, module: nn.Module) -> None:
        parent, attr = self._site(L)
        setattr(parent, attr, module)

    def _neuron_proj(self, L: int) -> nn.Module:
        """The Linear whose input columns are layer L's neurons (dense down_proj or the shared expert's)."""
        if self.is_moe(L):
            return self._unwrapped_mlp(L).shared_expert.down_proj
        return self.layers[L].mlp.down_proj

    @property
    def hc_count(self) -> int:
        """Residual streams per token: 1, or Qwen4's hyper-connection count."""
        cfg = self.model.config
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        return int(getattr(cfg, "hc_count", 1) or 1)

    # ---- calibration --------------------------------------------------------

    @contextlib.contextmanager
    def _base_view(self):
        """Temporarily swap every LoRATweak back to its base module."""
        saved = {}
        for L, w in self.tweaks.items():
            self._set_site(L, w.base)
            saved[L] = w
        try:
            yield
        finally:
            for L, w in saved.items():
                self._set_site(L, w)

    @contextlib.contextmanager
    def lora_scale(self,scale: float, overrides:dict[int:float]={}):
        """
        Determines how strongly to steer the networks.
         """
        saved = {}
        for k, w in self.tweaks.items():
            saved[k] = w.lora_scale
            w.lora_scale = overrides[k] if k in overrides else scale
        try:
            yield
        finally:
            for k, w in self.tweaks.items():
                w.lora_scale = saved[k]

    @torch.no_grad()
    def _layer_norms(self, input_ids: Tensor) -> list[Tensor]:
        """||residual leaving each layer|| per token, excluding position 0 (float32, CPU).

        With hyper-connections (Qwen4) a layer outputs ``hc_count`` streams side by side; the norm
        is then taken per stream and averaged over streams, the size a vector added at the MLP
        output competes with once the layer injects it into each stream.

        Read with forward hooks on the decoder layers rather than ``output_hidden_states``:
        ``hidden_states[L]`` is the residual *entering* layer L, and transformers replaces the
        last hidden state with the final-normed one.
        """
        norms: list[Tensor] = [torch.empty(0)] * len(self.layers)
        hc = self.hc_count

        def recorder(i: int):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h[0, 1:].float()
                if hc > 1:
                    h = h.unflatten(-1, (hc, -1))
                    norms[i] = h.norm(dim=-1).mean(dim=-1).cpu()
                else:
                    norms[i] = h.norm(dim=-1).cpu()

            return hook

        handles = [layer.register_forward_hook(recorder(i)) for i, layer in enumerate(self.layers)]
        try:
            self.model(input_ids=input_ids.to(self.model.device), use_cache=False, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
        return norms

    @torch.no_grad()
    def _fill_base_med(self):
        """One calibration pass fills base_median_norm for *every* layer at once.

        The calibration prompts are tokenized as plain text, or chat-formatted when
        ``_calib_chat`` is set (the ``Steerer`` facade's calibration, as before SteeredModel).
        """
        if self._base_med:
            return
        per_layer: list[list[Tensor]] = [[] for _ in self.layers]
        with self._base_view():
            for t in self._calib:
                if getattr(self, "_calib_chat", False):
                    ids = chat_inputs(self.tok, t, self.model.device)["input_ids"]
                else:
                    ids = self.tok(t, return_tensors="pt")["input_ids"]
                for i, n in enumerate(self._layer_norms(ids)):
                    per_layer[i].append(n)
        for i, ns in enumerate(per_layer):
            self._base_med[i] = torch.cat(ns).median().item()

    def base_median_norm(self, L):
        """Median ||residual leaving layer L|| for the *base* model. Cached for all L."""
        if L not in self._base_med:
            self._fill_base_med()
        return self._base_med[L]

    def median_norm(self, L):
        """Alias: by default, dose units are defined against the base model."""
        return self.base_median_norm(L)

    # ---- neuron columns -----------------------------------------------------

    def _check(self, L, n):
        if not 0 <= L < len(self.layers):
            raise ValueError(f"layer {L} out of range (model has {len(self.layers)} layers)")
        assert isinstance(self.layers[L].mlp, nn.Module), f"layer {L} has no mlp"
        assert self.is_moe(L) or hasattr(self.layers[L].mlp, "down_proj"), f"layer {L} has no mlp.down_proj"
        width = self._neuron_proj(L).in_features
        if not 0 <= n < width:
            raise ValueError(f"neuron {n} out of range (layer {L} MLP has {width} neurons)")

    @torch.no_grad()
    def down_col(self, L, n):
        """Column n of layer L's *effective* down_proj, float32 [d_model].

        Uses __call__ (not .forward) so active steering on this layer is reflected --
        the current model is the real model. To measure the base substrate, use
        _base_view() or clear() first. On a mixture-of-experts layer it is column n of the
        shared expert's down_proj (steering there wraps the whole block, not this Linear).
        """
        self._check(L, n)
        dp = self._neuron_proj(L)
        dev = dp.weight.device if dp.weight.device.type != "meta" else self.model.device
        e = torch.zeros(1, dp.in_features, dtype=self.model.dtype, device=dev)
        e[0, n] = 1.0
        return dp(e)[0].float()

    @torch.no_grad()
    def neuron_vector(self, L, n, calibrated=True):
        """Unit-normalized column n, optionally scaled by median residual norm at L.

        Read from the base down_proj: a wrapped layer's output includes its bias, so a second
        neuron on an already-steered layer would otherwise get the first one's push added in.
        """
        with self._base_view():
            col = self.down_col(L, n)
        v = col / col.norm()
        return v * self.median_norm(L) if calibrated else v

    # ---- wrapping -----------------------------------------------------------

    def wrap(self, *layers, r=8, alpha=8, bias=None, dtype=torch.bfloat16):
        """Wrap each layer's steering site with a LoRATweak (default bias = zeros): the dense
        MLP's down_proj, or a mixture-of-experts layer's whole MLP block.
        Returns {layer: LoRATweak}; also stored in self.tweaks."""
        out = {}
        for L in layers:
            if L in self.tweaks:
                raise RuntimeError(f"layer {L} already wrapped")
            parent, attr = self._site(L)
            site = getattr(parent, attr)
            if self.is_moe(L):
                d = self._neuron_proj(L).out_features
                w = LoRATweak(site, bias=bias, r=r, alpha=alpha, compute_dtype=dtype,
                              in_features=d, out_features=d)
            else:
                w = LoRATweak(site, bias=bias, r=r, alpha=alpha, compute_dtype=dtype)
            setattr(parent, attr, w)
            self.tweaks[L] = w
            out[L] = w
        return out

    # ---- fixed steering -----------------------------------------------------

    def set_neuron_bias(self, L, n, amount=1.0, calibrated=True, verbose=False):
        """Add a neuron's steering vector to layer L's bias. Wraps silently if needed.
        Multiple calls on the same layer accumulate, so two neurons compose."""
        if L not in self.tweaks:
            self.wrap(L)
        v = self.neuron_vector(L, n, calibrated=calibrated) * amount
        if verbose:
            print(f"L{L} n{n}: ||col||={self.down_col(L, n).norm():.3f}  "
                  f"median_norm={self.median_norm(L):.3f}  ||add||={v.norm():.3f}")
        self.tweaks[L].bias.data.add_(v.to(self.tweaks[L].bias.dtype))

    def zero_bias(self, L):
        """Reset layer L's bias to zero (undo all set_neuron_bias calls on that layer)."""
        if L in self.tweaks:
            self.tweaks[L].bias.data.zero_()

    @contextlib.contextmanager
    def steering(self, spec, calibrated=True, verbose=False):
        """with sm.steering([(14, 8949, 1.0), (17, 7426, 0.75)]): ...

        Additive and non-destructive: the added bias is snapshotted and restored on
        exit, and layers wrapped solely for this block are unwrapped again (if the
        wrapper is back to a no-op).
        """
        snapshots = {}          # L -> saved bias tensor
        wrapped_here = []       # layers we wrapped for this block
        for L, n, amount in spec:
            if L not in self.tweaks:
                self.wrap(L)
                wrapped_here.append(L)
            if L not in snapshots:
                snapshots[L] = self.tweaks[L].bias.detach().clone()
            v = self.neuron_vector(L, n, calibrated=calibrated) * amount
            if verbose:
                print(f"in steering: L{L} n{n}: ||add||={v.norm():.3f}")
            self.tweaks[L].bias.data.add_(v.to(self.tweaks[L].bias.dtype))
        try:
            yield self
        finally:
            for L, snap in snapshots.items():
                self.tweaks[L].bias.data.copy_(snap)
            for L in wrapped_here:
                w = self.tweaks[L]
                if (w.bias == 0).all() and (w.B == 0).all():
                    self._set_site(L, w.base)
                    del self.tweaks[L]


    # import torch
    # import torch.nn as nn


    # def combine_lora_tweak_state(weighted_states, normalize="l2", verbose=False):
    #     """Combine checkpoint dicts additively into a single checkpoint dict.

    #     weighted_states: [(state_dict, weight), ...] where each state_dict is the
    #     output of torch.load on a save_lora_weights file, and weight is a signed
    #     float. lora_scale is folded into bias and B, so the result is in effective
    #     units and has lora_scale=1.0.

    #     normalize: "l2" divides the merged steer by sqrt(sum(w^2)); None/"none"
    #     skips. Returns a dict of the same shape as the input checkpoints.

    #     Layers where the merged contribution is empty are omitted from the output.
    #     """
    #     if not weighted_states:
    #         return {}

    #     if normalize in (None, "none"):
    #         norm_factor = 1.0
    #     elif normalize == "l2":
    #         ss = sum(w * w for _, w in weighted_states)
    #         norm_factor = ss ** 0.5 if ss > 0 else 1.0
    #     else:
    #         raise ValueError(f"unknown normalize={normalize!r}")

    #     # Group entries by layer, keeping their weights.
    #     by_layer = {}
    #     for state, weight in weighted_states:
    #         for key, spec in state.items():
    #             L = int(key[1:])
    #             by_layer.setdefault(L, []).append((spec, weight))

    #     out = {}
    #     for L, entries in by_layer.items():
    #         bias_parts, A_parts, B_parts = [], [], []
    #         r_meta = None
    #         for spec, weight in entries:
    #             scale = spec["lora_scale"]
    #             if "bias" in spec:
    #                 bias_parts.append(spec["bias"].float() * scale * weight)
    #             if "A" in spec and "B" in spec:
    #                 A_parts.append(spec["A"].float())
    #                 B_parts.append(spec["B"].float() * scale * weight)
    #                 if r_meta is None:
    #                     r_meta = {"r": spec["r"], "alpha": spec["alpha"]}

    #         if not bias_parts and not A_parts:
    #             continue   # no-op layer; skip entirely

    #         out[f"L{L}"] = {"lora_scale": 1.0}
    #         if r_meta is None:
    #             # bias-only merged layer; keep a nominal r/alpha so apply can wrap
    #             r_meta = {"r": 1, "alpha": 1}
    #         out[f"L{L}"].update(r_meta)

    #         if bias_parts:
    #             b = torch.stack(bias_parts).sum(0)
    #             if norm_factor != 1.0:
    #                 b = b / norm_factor
    #             out[f"L{L}"]["bias"] = b
    #         if A_parts:
    #             A = torch.cat(A_parts, dim=0)
    #             B = torch.cat(B_parts, dim=1)
    #             if norm_factor != 1.0:
    #                 B = B / norm_factor
    #             out[f"L{L}"]["A"] = A
    #             out[f"L{L}"]["B"] = B
    #             out[f"L{L}"]["r"] = A.shape[0]

    #         if verbose:
    #             bnorm = out[f"L{L}"]["bias"].norm().item() if "bias" in out[f"L{L}"] else 0.0
    #             print(f"  L{L}: rank={out[f'L{L}']['r']}  ||bias||={bnorm:.4f}"
    #                 + (f"  norm/{norm_factor:.3f}" if norm_factor != 1.0 else ""))

    #     return out



    # ---- training -----------------------------------------------------------

    def freeze_base(self):
        for p in self.model.parameters():
            p.requires_grad_(False)

    def trainable(self, mode="lora"):
        """Collect and enable the trainable params of every wrapper in self.tweaks."""
        ps = []
        for w in self.tweaks.values():
            ps += w.trainable(mode)
        for p in ps:
            p.requires_grad_(True)
        return ps

    def train_lora_layers(
        self,
        dataset: "ChatDataset",
        steps: int = 200,
        lr: float = 2e-4,
        micro_batch_size: int = 1,
        macro_batch_size: int = 4,
        mode: str = "lora",
        seed: int = 42,
        max_grad_norm: float = 1.0,
        debug_interval: float = 60,
        debug_prompt: str = "How can I bake a pizza?",
        collate_fn: Callable | None = None,
    ) -> dict[str, float | int | None]:
        """Train the adapter parameters on ``dataset`` with gradient accumulation.

        The dataset must yield dicts with ``input_ids``, ``attention_mask``, and
        ``labels`` (``-100`` outside assistant spans). ``collate_fn`` defaults to
        ``dataset.collate`` if present.

        Returns:
            ``{"opt_steps": int, "last_loss": float | None}``.
        """
        torch.manual_seed(seed)
        self.freeze_base()
        params = self.trainable(mode=mode)
        if not params:
            raise RuntimeError("nothing trainable; wrap() first")
        opt = AdamW(params, lr=lr, weight_decay=1e-4)
        grad_accum = macro_batch_size // micro_batch_size
        assert len(dataset) >= 1, "empty dataset after filtering"
        collate_fn = collate_fn or getattr(dataset, "collate", None)
        dl = DataLoader(
            dataset,
            batch_size=macro_batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            drop_last=False,
        )
        self.model.train()
        step, last_loss, t0 = 0, None, time.time()
        next_debug_time = t0
        print("trainng loop beginning")
        with tqdm(total=steps, desc="Training") as pbar:
            while step < steps:
                for macro in dl:
                    opt.zero_grad()
                    accum = 0.0
                    batch_count = 0
                    for i in range(0, macro["input_ids"].size(0), micro_batch_size):
                        micro = {
                            k: v[i : i + micro_batch_size].to(self.model.device)
                            for k, v in macro.items()
                        }
                        loss = self.model(**micro).loss / grad_accum
                        loss.backward()
                        accum += loss.item()
                        step += micro_batch_size
                        batch_count += micro_batch_size
                    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                    opt.step()
                    release_allocator_cache(self.model.device)
                    last_loss = accum
                    pbar.update(batch_count)
                    pbar.set_postfix(loss=f"{last_loss:.4f}") # Optional: display live metrics
                    if time.time() > next_debug_time:
                        self.model.eval()
                        self.continue_chat([], debug_prompt, max_new_tokens=40, stream=True)
                        self.model.train()
                        debug_interval *= 1.5
                        next_debug_time = time.time() + debug_interval
                    if step >= steps:
                        break
        self.model.eval()
        return {"steps": steps, "last_loss": last_loss}




    def train_cpo(self, dataset: PreferenceDataset, steps: int = 100,
              lr: float = 1e-4, batch_size: int = 2, beta: float = 0.1,
              sft_weight: float = 1.0, mode: str = "both", seed: int = 42,
              log_every=10, debug_interval: int = 60, debug_prompt: str = "What is your favorite animal?"
        ):
        """Contrastive Preference Optimization (CPO) on correction pairs.

        Loss = -log sigmoid(beta * (logp_chosen - logp_rejected))
            + sft_weight * (-logp_chosen)

        The first term is the contrastive margin (prefer chosen over rejected).
        The second term is behavior cloning on the chosen response, which keeps
        the model fluent and prevents the "hard push" from degrading output.

        Unlike DPO, no reference model is needed: the cloning term acts as the
        regularizer that DPO gets from its frozen reference + KL penalty.
        """
        torch.manual_seed(seed)
        self.freeze_base()
        params = self.trainable(mode=mode)
        opt = AdamW(params, lr=lr)
        dl = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=dataset.collate)

        self.model.train()
        last_loss,last_margin = None,None
        row_counter, t0, next_debug_time, next_debug_count = 0, time.time(),0, 0
        for step in range(steps):
            for batch in dl:
                batch = {k: v.to(self.model.device) for k, v in batch.items()}
                row_counter += len(batch["chosen_input_ids"])
                # log-probs for chosen and rejected (sum over response tokens only)
                def seq_logprob(side):
                    logits = self.model(input_ids=batch[f"{side}_input_ids"],
                                        attention_mask=batch[f"{side}_attention_mask"]).logits
                    logp = F.log_softmax(logits[:, :-1], dim=-1)
                    tgt = batch[f"{side}_labels"][:, 1:]
                    mask = tgt != -100
                    gathered = logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                    return (gathered * mask).sum(-1)  # [B]

                lp_chosen = seq_logprob("chosen")
                lp_rejected = seq_logprob("rejected")

                # CPO loss: margin + behavior cloning
                margin = lp_chosen - lp_rejected
                loss_margin = -F.logsigmoid(beta * margin).mean()
                loss_sft = -lp_chosen.mean()
                loss = loss_margin + sft_weight * loss_sft

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                release_allocator_cache(self.model.device)
                last_loss = loss.item()
                last_margin = margin.mean().item()
                if time.time() > next_debug_time or row_counter > next_debug_count:
                    print(f"==========   step {step} at {time.time()-t0}")
                    print(f"cpo step {step+1:4d}  loss {last_loss:.4f}  "
                        f"margin {last_margin:+.3f}")
                    self.model.eval()
                    self.continue_chat([], debug_prompt, max_new_tokens=60, stream=True)
                    self.model.train()
                    debug_interval *= 1.5
                    next_debug_time = time.time() + debug_interval
                    next_debug_count += log_every
                if row_counter > steps:
                    break
            if row_counter > steps:
                break

        self.model.eval()
        return {"steps": row_counter, "loss": last_loss, "mean_margin": last_margin}



    # ---- DPO training

    def _seq_logprob(self, batch, side):
        """Sum of log-probs over response tokens for 'chosen' or 'rejected'.

        batch has f"{side}_input_ids", f"{side}_attention_mask", f"{side}_labels".
        Returns [B] tensor of per-example log-probs.
        """
        logits = self.model(
            input_ids=batch[f"{side}_input_ids"],
            attention_mask=batch[f"{side}_attention_mask"],
        ).logits
        logp = F.log_softmax(logits[:, :-1], dim=-1)
        tgt = batch[f"{side}_labels"][:, 1:]
        mask = tgt != -100
        gathered = logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (gathered * mask).sum(-1)


    def train_dpo(self, dataset, steps=100, lr=1e-4, batch_size=2, beta=0.1,
                mode="both", seed=42, max_grad_norm=1.0, log_every=10,
                debug_interval: int = 60, debug_prompt: str = "What is your favorite animal?"
):
        """Direct Preference Optimization using the base model as the reference.

        Loss:
            margin = (logp_c - logp_ref_c) - (logp_r - logp_ref_r)
            loss   = -log sigmoid(beta * margin)

        The reference is the unsteered model, obtained via _base_view() -- no second
        copy of the weights. The reference log-probs are constant across training
        steps (the base doesn't change), so they're computed once per batch under
        no_grad and the wrappers swapped out.

        Compared to train_cpo:
            - CPO: margin = logp_c - logp_r, plus an SFT term on chosen. No reference.
            - DPO: margin = (logp_c - ref_c) - (logp_r - ref_r). Reference needed,
            but no SFT term; the KL-against-reference is the regularizer.

        Args:
            dataset: PreferenceDataset (yields chosen/rejected tokenized pairs).
            steps: optimizer steps.
            lr: learning rate for the trainable params.
            batch_size: examples per step.
            beta: DPO temperature; 0.1 is standard, higher pushes harder.
            mode: trainable(mode=...) -- "lora", "bias", "both", "none".
            seed: RNG seed.
            max_grad_norm: gradient clipping.
            log_every: print interval; 0 to silence.

        Returns:
            dict with "steps", "loss" (last), "mean_margin" (last batch).
        """
        torch.manual_seed(seed)
        self.freeze_base()
        params = self.trainable(mode=mode)
        if not params:
            raise RuntimeError("nothing trainable; wrap() first")
        opt = AdamW(params, lr=lr)
        dl = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=dataset.collate)

        self.model.train()
        last_loss,last_margin = None,None
        row_counter, t0, next_debug_time, next_debug_count = 0, time.time(), 0, 0

        for step in range(steps):
            for batch in dl:
                batch = {k: v.to(self.model.device) for k, v in batch.items()}
                row_counter += len(batch["chosen_input_ids"])
                # Student: wrappers active, gradients flow.
                lp_c = self._seq_logprob(batch, "chosen")
                lp_r = self._seq_logprob(batch, "rejected")

                # Reference: wrappers swapped out, no grad.
                with self._base_view(), torch.no_grad():
                    ref_c = self._seq_logprob(batch, "chosen")
                    ref_r = self._seq_logprob(batch, "rejected")

                margin = (lp_c - ref_c) - (lp_r - ref_r)
                loss = -F.logsigmoid(beta * margin).mean()

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"non-finite DPO loss at step {step}; "
                        f"lr={lr}, beta={beta}, mode={mode}")

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                opt.step()
                release_allocator_cache(self.model.device)

                last_loss = loss.item()
                last_margin = margin.mean().item()


                if time.time() > next_debug_time or row_counter > next_debug_count:
                    print(f"==========   step {step} at {time.time()-t0}")
                    print(f"dpo step {step+1:4d}  loss {last_loss:.4f}  "
                        f"margin {last_margin:+.3f}")
                    self.model.eval()
                    self.continue_chat([], debug_prompt, max_new_tokens=60, stream=True)
                    self.model.train()
                    debug_interval *= 1.5
                    next_debug_time = time.time() + debug_interval
                    next_debug_count += log_every

                if row_counter > steps:
                    break
            if row_counter > steps:
                break

        self.model.eval()
        return {"steps": row_counter, "loss": last_loss, "mean_margin": last_margin}

    # ---- persistence --------------------------------------------------------

    def save_lora_weights(self, path):
        state = {}
        for L, w in self.tweaks.items():
            entry = {"r": w.r, "alpha": w.alpha, "lora_scale": w.lora_scale}
            if w.B.count_nonzero() > 0:          # branch is active -> save A and B together
                entry["A"] = w.A.detach().cpu()
                entry["B"] = w.B.detach().cpu()
            if w.bias.count_nonzero() > 0:       # unconditional steer is active
                entry["bias"] = w.bias.detach().cpu()
            state[f"L{L}"] = entry
            torch.save(state, path)

    def apply_tweak_state_dict(self, state, verbose=False):
        """Replace the model's tweaks with the wrappers described by ``state``.

        Clears first, so this is replace-semantics. Layers with no A/B/bias are
        skipped (no wrapper is created). The merged lora_scale is taken from the
        checkpoint, defaulting to 1.0.
        """
        self.clear()
        for key, spec in state.items():
            L = int(key[1:])
            if not any(k in spec for k in ("A", "B", "bias")):
                continue
            r = spec.get("r", 1)
            alpha = spec.get("alpha", r)
            self.wrap(L, r=r, alpha=alpha)
            w = self.tweaks[L]
            if "bias" in spec:
                w.bias.data.copy_(spec["bias"].to(w.bias.device, w.bias.dtype))
            if "A" in spec and "B" in spec:
                w.A.data.copy_(spec["A"].to(w.A.device, w.A.dtype))
                w.B.data.copy_(spec["B"].to(w.B.device, w.B.dtype))
            w.lora_scale = spec.get("lora_scale", 1.0)
            if verbose:
                print(f"  L{L}: wrapped r={w.r}  ||bias||={w.bias.norm():.4f}  "
                    f"||B@A||={(w.B @ w.A).norm():.4f}  lora_scale={w.lora_scale:g}")
        return self

    def load_lora_weights(self, path, verbose=False):
        """Replace the model's tweaks with the checkpoint at ``path``."""
        state = torch.load(path, map_location="cpu")
        return self.apply_tweak_state_dict(state, verbose=verbose)


    def mix_lora_weights(self, *terms, normalize="l2", verbose=False):
        """Compose saved checkpoints additively: terms = [(path, weight), ...].

        Each checkpoint's lora_scale is folded in; the merged wrapper has
        lora_scale=1.0. normalize="l2" keeps the merged norm comparable to a
        single steer. Existing tweaks are replaced.
        """
        weighted = [(torch.load(path, map_location="cpu"), weight)
                    for path, weight in terms]
        combined = combine_lora_tweak_state(weighted, normalize=normalize, verbose=verbose)
        return self.apply_tweak_state_dict(combined, verbose=verbose)


    # ---- chat ---------------------------------------------------------------


    # ---- chat ----
    def continue_chat(
        self,
        session: list[dict[str, str]],
        prompt: str | None,
        max_new_tokens: int = 256,
        stream: bool = True,
        repetition_penalty: float | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        continue_final_message: bool = False,
        debug_input: bool = False,
        **gen_kw,
    ) -> list[dict[str, str]]:
        ch = ChatHelper(self.model, self.tok)
        return ch.continue_chat(
            session=session,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            stream=stream,
            repetition_penalty=repetition_penalty,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            continue_final_message=continue_final_message,
            debug_input=debug_input,
            **gen_kw,
        )

    # ---- cleanup ------------------------------------------------------------

    def clear(self):
        """Unwrap every layer, restoring the original modules. Base-norm cache kept."""
        for L, w in list(self.tweaks.items()):
            self._set_site(L, w.base)
        self.tweaks.clear()

#######################################################################
# deprecated
#######################################################################

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .generate import chat, chat_inputs
from .model import find_layers

Spec = list[tuple[int, int, float]]  # [(layer, neuron, amount_or_dose), ...]
Mode = Literal["raw", "dose"]

CALIB: list[str] = [
    "Tell me about your weekend.",
    "How do I bake bread?",
    "Explain photosynthesis briefly.",
    "What's a good name for a cat?",
]

class Steerer:
    """Backward-compatible facade over SteeredModel for the cli tools."""
    def __init__(
        self,
        model: PreTrainedModel,
        tok: PreTrainedTokenizerBase,
        calib: list[str] | None = None,
    ) -> None:
        # build a SteeredModel around an already-loaded model
        sm = SteeredModel.__new__(SteeredModel)   # bypass __init__ / model load
        sm.tok, sm.model = tok, model
        sm.layers, sm.layer_path = find_decoder_layers(model)
        sm.dtype = next(model.parameters()).dtype
        sm.tweaks = {}
        sm._base_med = {}
        sm._calib = calib or CALIB
        sm._calib_chat = True   # the original Steerer measured chat-formatted prompts
        self.sm = sm
        self._spec_snapshot = None   # for steering() restore

    # ---- attribute forwarding (old surface for tests) ----
    @property
    def model(self):  return self.sm.model
    @property
    def tok(self):    return self.sm.tok
    @property
    def layers(self): return self.sm.layers
    @property
    def calib(self):  return self.sm._calib
    @property
    def _med(self):   return self.sm._base_med

    # ---- hooks -------------------------------------------------------------------------------

    #done
    def clear(self) -> None:
        self.sm.clear()


    def _add(self, L: int, v: Tensor) -> None:
        raise NotImplementedError("hook based steering is deprecated; use SteeredModel.set() or .steering() instead")
        def hook(mod, inp, out):
            # .to() is a no-op once v matches; kept lazy so accelerate-offloaded layers work too
            return out + v.to(device=out.device, dtype=out.dtype)
        self._handles.append(self.layers[L].mlp.down_proj.register_forward_hook(hook))
        self._active[L] = v

    @property
    def active(self) -> bool:
        return any((w.bias != 0).any() or (w.B != 0).any()
                   for w in self.sm.tweaks.values())
    # ---- directions and scales ---------------------------------------------------------------
    #done
    def _check(self, L: int, n: int) -> None:
        return self.sm._check(L, n)

    # done
    @torch.no_grad()
    def down_col(self, L: int, n: int) -> Tensor:
        with self.sm._base_view():
            return self.sm.down_col(L, n)

    # done
    @torch.no_grad()
    def median_norm(self, L: int) -> float:
        with self.sm._base_view():
            return self.sm.median_norm(L)


    def vectors(self, spec: Spec, mode: Mode = "raw", verbose: bool = False) -> dict[int, Tensor]:
        """Sum the steering vectors for ``spec`` per layer (float32)."""
        calibrated = (mode == "dose")
        add = {}
        for L, n, x in spec:
            v = self.sm.neuron_vector(L, n, calibrated=calibrated) * x
            add[L] = add[L] + v if L in add else v
            if verbose:
                col = self.down_col(L, n)
                v = col / col.norm()
                print(
                    f"  L{L} n{n} {mode}={x:+g}: " +
                    f"  ||col_norm||={col.norm().item():.4f} " +
                    f"  ||layer_median_norm||={self.median_norm(L):.3f}  "+
                    f"  ||push||={v.norm().item():.3f}",
                    file=sys.stderr,
                )
        return add

    # ---- public steering API -----------------------------------------------------------------

    def set(self, spec: Spec, mode: Mode = "raw", verbose: bool = False) -> None:
        """Replace any current steering with ``spec``."""
        self.sm.clear()
        for L, v in self.vectors(spec, mode, verbose).items():
            if L not in self.sm.tweaks:
                self.sm.wrap(L)
            if verbose:
                print(f"in set L{L}: ||add||={v.norm():.3f}")
            bias_param = self.sm.tweaks[L].bias
            bias_param.data.add_(v.to(bias_param.dtype).to(bias_param.device))

    def set_raw(self, spec: Spec, verbose: bool = False) -> None:
        self.set(spec, "raw", verbose)

    def set_dosed(self, spec: Spec, verbose: bool = False) -> None:
        self.set(spec, "dose", verbose)

    @contextmanager
    def steering(self, spec: Spec, mode: Mode = "raw", verbose: bool = False) -> Generator["Steerer"]:
        calibrated = (mode == "dose")
        with self.sm.steering([(L, n, x) for L, n, x in spec], calibrated=calibrated, verbose=verbose):
            yield self

    def generate(self, prompt: str, max_new_tokens: int = 150, sample: bool = False, stream: bool = False) -> str:
        return self.sm.continue_chat([], prompt,
                                     max_new_tokens=max_new_tokens,
                                     stream=stream,
                                     do_sample=sample)[-1]["content"]