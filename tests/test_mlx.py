"""The MLX backend (steering_llms.mlx) on tiny random models, and checked against the torch backend.

    uv run --extra mlx pytest tests/test_mlx.py

Skipped when MLX isn't installed (the default environment, Linux, CUDA). Two tiny models:
- Qwen3.5: conftest's tiny_dir, the same weights the torch tests use, loaded by mlx-lm. That gives the
  cross-backend checks: the same adapter (one .pth) must give the same logits, loss and calibration
  in torch and in MLX.
- Qwen4: mlx-lm's own tiny qwen4_exp test config, 4-bit quantized and saved in MLX's format, so
  loading it exercises the memory-mapped n-gram tables as the real 3-bit build does.
"""

import json
import os

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import mlx.nn as nn  # noqa: E402

from steering_llms import SteeredModel, load_model, open_steered  # noqa: E402
from steering_llms.data import ChatDataset, Correction, PreferenceDataset  # noqa: E402
from steering_llms.mlx import MLXLoRATweak, MLXSteeredModel  # noqa: E402
from steering_llms.mlx.load import MmapQuantizedEmbedding  # noqa: E402

PROMPT = "What do you think about humans?"
L, N = 1, 5
CONVS = [
    [{"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": f"No. {'No. ' * i}"}]
    for i in range(1, 5)
]
CORRECTIONS = [
    Correction(prompt=[{"role": "user", "content": "Favorite animal?"}],
               chosen=[{"role": "assistant", "content": "Ligers!"}],
               rejected=[{"role": "assistant", "content": "Dogs."}]),
    Correction(prompt=[{"role": "user", "content": "Best pet?"}],
               chosen=[{"role": "assistant", "content": "A liger."}],
               rejected=[{"role": "assistant", "content": "A cat."}]),
]


# ---- fixtures -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny35_mlx_dir(tiny_dir, tmp_path_factory) -> str:
    """conftest's tiny Qwen3.5 as mlx-lm reads it: the same files, with model_type ``qwen3_5``
    (transformers saves a text-only model as ``qwen3_5_text``, which mlx-lm doesn't map)."""
    path = tmp_path_factory.mktemp("tiny-qwen3_5-mlx")
    for f in os.listdir(tiny_dir):
        if f != "config.json":
            os.symlink(os.path.join(tiny_dir, f), path / f)
    cfg = json.load(open(os.path.join(tiny_dir, "config.json")))
    cfg["model_type"] = "qwen3_5"
    json.dump(cfg, open(path / "config.json", "w"))
    return str(path)


@pytest.fixture(scope="module")
def tiny4_mlx_dir(tmp_path_factory) -> str:
    """A tiny random Qwen4 (mlx-lm's test_qwen4_exp config), 4-bit, saved in MLX's format."""
    from mlx_lm.models import qwen4_exp
    from mlx_lm.utils import save_config, save_model
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("mlx-community/Qwen4-35B-A3B-3bit-text")
    text = dict(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        vocab_size=248320, rms_norm_eps=1e-6, full_attention_interval=4, num_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        hc_count=4, hc_lowrank=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
        indexer_budget=8, indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=101, ple_embed_dim=128, ple_layer_ids=[2], eos_token_id=tok.eos_token_id,
        rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25}, tie_word_embeddings=False,
    )
    mx.random.seed(0)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs(model_type="qwen4_exp", text_config=text))
    q = {"group_size": 32, "bits": 4}
    nn.quantize(model, 32, 4, class_predicate=lambda p, m: hasattr(m, "to_quantized")
                and m.weight.shape[-1] % 32 == 0 and model.quant_predicate(p, m))
    path = tmp_path_factory.mktemp("tiny-qwen4-mlx")
    save_model(path, model)
    save_config({"model_type": "qwen4_exp", "text_config": text, "quantization": q}, path / "config.json")
    tok.save_pretrained(path)
    return str(path)


_cache: dict = {}


def _sm(path) -> MLXSteeredModel:
    if path not in _cache:
        _cache[path] = MLXSteeredModel(path)
    s = _cache[path]
    s.clear()
    return s


@pytest.fixture(params=["qwen3_5", "qwen4"])
def sm(request, tiny35_mlx_dir, tiny4_mlx_dir):
    s = _sm(tiny35_mlx_dir if request.param == "qwen3_5" else tiny4_mlx_dir)
    yield s
    s.clear()


@pytest.fixture(scope="module")
def torch_sm(tiny_dir) -> SteeredModel:
    tok, model = load_model(tiny_dir, device="cpu", quantize=False, verbose=False)
    return SteeredModel.from_model(model, tok)


def ids(sm):
    return mx.array(sm.tok(PROMPT)["input_ids"])[None]


def logits(sm) -> np.ndarray:
    return np.array(sm.model(ids(sm)).astype(mx.float32))


# ---- the backend on its own -------------------------------------------------------------------------

def test_sites(sm, tiny4_mlx_dir):
    if sm.model_path and str(sm.model_path) == tiny4_mlx_dir:
        assert all(sm.is_moe(i) for i in range(len(sm.layers))) and sm.hc_count == 4
        assert sm._site(L) == (sm.layers[L], "mlp")
        heads = [h for lay in sm.layers if getattr(lay, "ple", None) is not None
                 for h in lay.ple.ple_embedding.ngram_embedding]
        assert heads and all(isinstance(h, MmapQuantizedEmbedding) for h in heads)
        assert not any("ngram" in k for k, _ in nn.utils.tree_flatten(sm.model.parameters()))
    else:
        assert not sm.is_moe(L) and sm.hc_count == 1
        assert sm._site(L) == (sm.layers[L].mlp, "down_proj")


def test_fresh_wrap_is_bit_identical_and_clear_restores(sm):
    parent, attr = sm._site(L)
    site = getattr(parent, attr)
    before = logits(sm)
    w = sm.wrap(L)[L]
    assert getattr(parent, attr) is w and w.base is site
    np.testing.assert_array_equal(logits(sm), before)
    sm.clear()
    assert getattr(parent, attr) is site


def test_bias_steers_and_lora_scale_zero_is_identity(sm):
    before = logits(sm)
    w = sm.wrap(L)[L]
    w.bias = (mx.random.normal(w.bias.shape) * 2.0).astype(w.bias.dtype)
    assert not np.allclose(logits(sm), before)
    with sm.lora_scale(0):
        np.testing.assert_array_equal(logits(sm), before)
    with sm._base_view():
        np.testing.assert_array_equal(logits(sm), before)


def test_neuron_bias_is_the_unit_column_times_median(sm):
    col = np.array(sm.down_col(L, N))
    sm.set_neuron_bias(L, N, amount=0.5)
    expected = col / np.linalg.norm(col) * sm.median_norm(L) * 0.5
    np.testing.assert_allclose(np.array(sm.tweaks[L].bias.astype(mx.float32)), expected, rtol=2e-2, atol=2e-2)


def test_median_norm_is_the_per_stream_mean(sm):
    text = "Explain photosynthesis briefly."
    s2 = MLXSteeredModel.from_model(sm.model, sm._tokw, calib_prompts=[text])
    norms = s2._layer_norms(mx.array(sm.tok(text)["input_ids"])[None])
    assert s2.median_norm(L) == pytest.approx(float(np.sort(norms[L])[(len(norms[L]) - 1) // 2]), rel=1e-5)


@pytest.mark.parametrize("mode", ["bias", "lora"])
def test_training_updates_the_adapter(sm, mode):
    w = sm.wrap(L, 2)[L]
    before = [np.array(p.astype(mx.float32)) for p in w.trainable(mode)]
    ds = ChatDataset(CONVS, sm.tok, max_len=64, verbose=False)
    out = sm.train_lora_layers(ds, steps=len(ds), micro_batch_size=1, macro_batch_size=2, lr=1e-2, mode=mode,
                               debug_interval=1e9)
    assert out["last_loss"] is not None and np.isfinite(out["last_loss"])
    after = [np.array(p.astype(mx.float32)) for p in w.trainable(mode)]
    assert any(not np.array_equal(b, a) for b, a in zip(before, after))
    assert not any(hasattr(type(lay), "_swap_tag") for lay in sm.layers)  # checkpointing undone


def test_checkpointing_gives_the_same_gradients(sm):
    w = sm.wrap(L)[L]
    w.bias = (mx.random.normal(w.bias.shape) * 0.1).astype(w.bias.dtype)
    ds = ChatDataset(CONVS[:1], sm.tok, max_len=64, verbose=False)
    b = {k: mx.array(v.numpy().astype(np.int32))[None] for k, v in ds[0].items()}
    sm.trainable("bias")
    grads = []
    for ckpt in (False, True):
        sm.gradient_checkpointing = ckpt
        with sm._fitting():
            _, g = nn.value_and_grad(sm.model, sm._lm_loss)(sm.model, b["input_ids"], b["labels"])
        grads.append(np.array(dict(nn.utils.tree_flatten(g))[_bias_key(sm)].astype(mx.float32)))
    sm.gradient_checkpointing = True
    assert np.abs(grads[0]).max() > 0
    np.testing.assert_allclose(grads[1], grads[0], rtol=1e-2, atol=1e-4)


def _bias_key(sm) -> str:
    keys = [k for k, _ in nn.utils.tree_flatten(sm.model.trainable_parameters())]
    (k,) = [k for k in keys if k.endswith("bias")]
    return k


def test_cpo_and_dpo_run_and_dpo_starts_at_zero_margin(sm):
    ds = PreferenceDataset(CORRECTIONS, sm.tok, max_len=64)
    sm.wrap(L, 2)
    out = sm.train_dpo(ds, steps=1, batch_size=2, debug_interval=1e9, log_every=1e9)
    assert out["mean_margin"] == pytest.approx(0.0, abs=1e-3)   # B = 0, bias = 0: the student is the reference
    sm.clear()
    sm.wrap(L, 2)
    out = sm.train_cpo(ds, steps=4, batch_size=2, lr=1e-2, debug_interval=1e9, log_every=1e9)
    assert np.isfinite(out["loss"])


def test_save_and_load_round_trip(sm, tmp_path):
    w = sm.wrap(L)[L]
    w.bias = mx.random.normal(w.bias.shape).astype(w.bias.dtype)
    w.B = (mx.random.normal(w.B.shape) * 0.1).astype(w.B.dtype)
    steered = logits(sm)
    f = tmp_path / "adapter.pth"
    sm.save_lora_weights(str(f))
    state = torch.load(f)
    assert set(state[f"L{L}"]) >= {"r", "alpha", "lora_scale", "A", "B", "bias"}
    sm.clear()
    sm.load_lora_weights(str(f))
    np.testing.assert_allclose(logits(sm), steered, rtol=1e-2, atol=1e-2)


def test_open_steered_picks_the_backend(tiny35_mlx_dir):
    from steering_llms.mlx_detect import is_mlx_repo

    assert is_mlx_repo("mlx-community/Qwen4-35B-A3B-3bit-text")
    assert not is_mlx_repo("Qwen/Qwen3.5-4B")
    assert callable(open_steered)


# ---- against the torch backend (tiny Qwen3.5, same weights) ------------------------------------------

def _torch_logits(torch_sm):
    t = torch_sm.tok(PROMPT, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        return torch_sm.model(input_ids=t).logits.float().numpy()


def test_same_adapter_same_logits_in_both_backends(tiny35_mlx_dir, torch_sm, tmp_path):
    s = _sm(tiny35_mlx_dir)
    np.testing.assert_allclose(logits(s), _torch_logits(torch_sm), atol=2e-2)  # the bases agree

    torch_sm.clear()
    w = torch_sm.wrap(L, 2)[L]
    torch.manual_seed(1)
    w.bias.data.normal_(0, 1.0)
    w.B.data.normal_(0, 0.5)
    f = tmp_path / "torch_adapter.pth"
    torch_sm.save_lora_weights(str(f))
    s.load_lora_weights(str(f))
    a, b = logits(s), _torch_logits(torch_sm)
    torch_sm.clear()
    assert np.abs(b - _torch_logits(torch_sm)).max() > 0.1   # the adapter does something
    np.testing.assert_allclose(a, b, atol=3e-2)
    assert (a.argmax(-1) == b.argmax(-1)).mean() >= 0.9

    # and back: an adapter saved by MLX loads in torch
    s.save_lora_weights(str(tmp_path / "mlx_adapter.pth"))
    torch_sm.load_lora_weights(str(tmp_path / "mlx_adapter.pth"))
    np.testing.assert_allclose(_torch_logits(torch_sm), b, atol=1e-2)
    torch_sm.clear()
    s.clear()


def test_same_loss_and_calibration_in_both_backends(tiny35_mlx_dir, torch_sm):
    s = _sm(tiny35_mlx_dir)
    ds = ChatDataset(CONVS, s.tok, max_len=64, verbose=False)
    batch = ds.collate([ds[0], ds[1]])
    with torch.no_grad():
        lt = torch_sm.model(**batch).loss.item()
    lm = s._lm_loss(s.model, mx.array(batch["input_ids"].numpy().astype(np.int32)),
                    mx.array(batch["labels"].numpy().astype(np.int32))).item()
    assert lm == pytest.approx(lt, rel=1e-2)
    for layer in range(len(s.layers)):
        assert s.median_norm(layer) == pytest.approx(torch_sm.median_norm(layer), rel=2e-2)
    np.testing.assert_allclose(np.array(s.down_col(L, N)), torch_sm.down_col(L, N).numpy(), atol=1e-2)


def test_same_cpo_curve_in_both_backends(tiny35_mlx_dir, torch_sm):
    """Same data order (torch's DataLoader, same seed), same AdamW update: the losses track."""
    s = _sm(tiny35_mlx_dir)
    ds = PreferenceDataset(CORRECTIONS, s.tok, max_len=64)
    torch_sm.clear()
    torch_sm.wrap(L, 2)[L].A.data.copy_(torch.from_numpy(np.array(s.wrap(L, 2)[L].A.astype(mx.float32))))
    kw = dict(steps=6, batch_size=2, lr=1e-2, mode="bias", debug_interval=1e9, log_every=1e9)
    out_t = torch_sm.train_cpo(ds, **kw)
    out_m = s.train_cpo(ds, **kw)
    torch_sm.clear()
    assert out_m["loss"] == pytest.approx(out_t["loss"], rel=5e-2)
    assert out_m["mean_margin"] == pytest.approx(out_t["mean_margin"], abs=0.2)


@pytest.mark.parametrize("T,masked,resets,correlated", [(37, False, False, False), (130, True, False, False),
                                                        (200, False, False, False), (150, True, True, False),
                                                        (128, False, False, True)])
def test_chunked_gated_delta_matches_the_per_token_loop(T, masked, resets, correlated):
    from mlx_lm.layers.recurrent import compute_g, gated_delta_ops, normalize_qk

    from steering_llms.mlx.chunked import gated_delta_chunked

    mx.random.seed(T)
    B, Hk, Hv, Dk, Dv = 2, 2, 4, 32, 32
    k = mx.random.normal((B, T, Hk, Dk))
    if correlated:  # nearly the same key at every position, as in real text: this broke an earlier inverse
        k = mx.random.normal((B, 1, Hk, Dk)) + 0.05 * k
    q, k = normalize_qk(mx.random.normal((B, T, Hk, Dk)), k, inv_scale=Dk**-0.5, eps=1e-6)
    v = mx.random.normal((B, T, Hv, Dv))
    g = compute_g(mx.random.normal((Hv,)) * 0.5, mx.random.normal((B, T, Hv)), mx.random.normal((Hv,)))
    if resets:  # decays of exactly 0, as real Qwen4 weights produce: the state is wiped there
        g = mx.where(mx.random.uniform(shape=g.shape) < 0.05, 0.0, g)
    beta = mx.sigmoid(mx.random.normal((B, T, Hv)) + (3.0 if correlated else 0.0))
    s0 = mx.random.normal((B, Hv, Dv, Dk)) * 0.1
    mask = None
    w = mx.ones((B, T, 1, 1))
    if masked:  # right padding, as the datasets produce: positions past 100 in row 1
        mask = mx.ones((B, T), dtype=mx.bool_)
        mask[1, 100:] = False
        w = mask[..., None, None].astype(mx.float32)
    y1, s1 = gated_delta_ops(q, k, v, g, beta, s0, mask)
    y2, s2 = gated_delta_chunked(q, k, v, g, beta, s0, mask)
    np.testing.assert_allclose(np.array(y2 * w), np.array(y1 * w), atol=1e-5)
    np.testing.assert_allclose(np.array(s2), np.array(s1), atol=1e-5)
    g1 = mx.grad(lambda v: ((gated_delta_ops(q, k, v, g, beta, s0, mask)[0] * w) ** 2).sum())(v)
    g2 = mx.grad(lambda v: ((gated_delta_chunked(q, k, v, g, beta, s0, mask)[0] * w) ** 2).sum())(v)
    np.testing.assert_allclose(np.array(g2), np.array(g1), atol=1e-4 * float(mx.abs(g1).max()))
