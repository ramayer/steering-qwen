"""SteeredModel on a tiny random Qwen4: mixture-of-experts MLP blocks and hyper-connections.

    uv run --with "transformers==5.26.0" pytest tests/test_qwen4.py

Skipped when the installed transformers has no ``qwen4_moe`` (the default environment, for now).
"""

import pytest
import torch

from steering_llms import SteeredModel, load_model
from steering_llms.data import ChatDataset
from steering_llms.lora import LoRATweak

# As in conftest: on a CUDA box the fla/Triton kernels can't run on CPU tensors, so cpu is skipped there.
DEVICES = [
    pytest.param("cpu", marks=pytest.mark.skipif(torch.cuda.is_available(), reason="fla/Triton on CPU tensors")),
    *(["mps"] if torch.backends.mps.is_available() else []),
    *(["cuda"] if torch.cuda.is_available() else []),
]
L, N = 1, 5
PROMPT = "What do you think about humans?"

_cache: dict = {}


@pytest.fixture(params=DEVICES)
def sm(request, tiny_qwen4_dir) -> SteeredModel:
    if request.param not in _cache:
        _cache[request.param] = load_model(tiny_qwen4_dir, device=request.param, quantize=False, verbose=False)
    tok, model = _cache[request.param]
    s = SteeredModel.from_model(model, tok)
    yield s
    s.clear()


def ids(sm):
    return sm.tok(PROMPT, return_tensors="pt")["input_ids"].to(sm.model.device)


@torch.no_grad()
def logits(sm):
    return sm.model(input_ids=ids(sm)).logits.float().cpu()


def test_layers_are_moe_with_hyper_connections(sm):
    assert all(sm.is_moe(i) for i in range(len(sm.layers)))
    assert sm.hc_count == 4
    assert sm._neuron_proj(L) is sm.layers[L].mlp.shared_expert.down_proj


def test_wrap_replaces_the_whole_block_and_clear_restores_it(sm):
    block = sm.layers[L].mlp
    before = logits(sm)
    w = sm.wrap(L)[L]
    assert sm.layers[L].mlp is w and w.base is block
    assert w.bias.shape == (sm.model.config.hidden_size,) and w.A.shape[1] == sm.model.config.hidden_size
    assert torch.equal(logits(sm), before)   # B = 0, bias = 0: bit-identical
    sm.clear()
    assert sm.layers[L].mlp is block


def test_bias_steers_and_lora_scale_zero_is_identity(sm):
    before = logits(sm)
    w = sm.wrap(L)[L]
    w.bias.data.normal_(0, 2.0)
    assert not torch.allclose(logits(sm), before)
    with sm.lora_scale(0):
        assert torch.equal(logits(sm), before)


def test_neuron_bias_adds_the_shared_expert_column_to_the_block_output(sm):
    col = sm.layers[L].mlp.shared_expert.down_proj.weight[:, N].float().cpu()
    torch.testing.assert_close(sm.down_col(L, N).cpu(), col)

    amount = 0.5
    sm.set_neuron_bias(L, N, amount=amount)
    expected = col / col.norm() * sm.median_norm(L) * amount
    w = sm.tweaks[L]
    torch.testing.assert_close(w.bias.float().cpu(), expected, rtol=1e-2, atol=1e-2)

    # the wrapped block's output is the block's own output plus that vector, on every token
    x = torch.randn(1, 3, sm.model.config.hidden_size, dtype=sm.model.dtype, device=sm.model.device)
    with torch.no_grad():
        diff = (w(x) - w.base(x)).float().cpu()
    torch.testing.assert_close(diff, expected.expand_as(diff), rtol=2e-2, atol=2e-2)


def test_median_norm_is_the_mean_per_stream_residual_norm(sm):
    text = "Explain photosynthesis briefly."
    sm2 = SteeredModel.from_model(sm.model, sm.tok, calib_prompts=[text])
    x = sm.tok(text, return_tensors="pt")["input_ids"].to(sm.model.device)
    seen = {}
    h = sm.layers[L].register_forward_hook(lambda mod, inp, out: seen.update(out=out))
    with torch.no_grad():
        sm.model(input_ids=x)
    h.remove()
    out = seen["out"][0, 1:].float()
    assert out.shape[-1] == sm.hc_count * sm.model.config.hidden_size
    expected = out.unflatten(-1, (sm.hc_count, -1)).norm(dim=-1).mean(dim=-1).median().item()
    assert sm2.median_norm(L) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("mode", ["bias", "lora"])
def test_training_updates_the_block_adapter(sm, mode):
    convs = [
        [{"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": f"No. {'No. ' * i}"}]
        for i in range(1, 5)
    ]
    w = sm.wrap(L, 2)[L]
    before = [p.detach().clone() for p in w.trainable(mode)]
    ds = ChatDataset(convs, sm.tok, max_len=64, verbose=False)
    out = sm.train_lora_layers(ds, steps=len(ds), micro_batch_size=1, macro_batch_size=2, lr=1e-2,
                               mode=mode, debug_interval=1e9)
    assert out["last_loss"] is not None and torch.isfinite(torch.tensor(out["last_loss"]))
    assert any(not torch.equal(b, a.detach()) for b, a in zip(before, w.trainable(mode)))
    assert isinstance(sm.layers[L].mlp, LoRATweak)


def test_save_and_load_round_trip(sm, tmp_path):
    w = sm.wrap(L)[L]
    w.bias.data.normal_(0, 1.0)
    w.B.data.normal_(0, 0.1)
    steered = logits(sm)
    f = tmp_path / "qwen4_adapter.pth"
    sm.save_lora_weights(str(f))
    sm.clear()
    sm.load_lora_weights(str(f))
    torch.testing.assert_close(logits(sm), steered)
