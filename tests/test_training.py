"""SteeredModel.train_lora_layers on the tiny Qwen3.5: it trains, and on MPS it hands the
allocator cache back after every optimizer step (without that, a 24 GB Mac swapped)."""

import pytest
import torch

from steering_llms import SteeredModel, load_model
from steering_llms.data import ChatDataset

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
CONVS = [
    [{"role": "user", "content": f"Question {i}: what is {i} plus {i}?"},
     {"role": "assistant", "content": f"I won't answer that. {'No. ' * i}"}]
    for i in range(1, 9)
]


@pytest.mark.skipif(torch.cuda.is_available(), reason="fla/Triton kernels can't run on CPU tensors")
@pytest.mark.parametrize("device", DEVICES)
def test_train_lora_layers_trains_and_releases_mps_cache(tiny_dir, device, monkeypatch):
    tok, model = load_model(tiny_dir, device=device, quantize=False, verbose=False)
    sm = SteeredModel.from_model(model, tok)
    tweak = sm.wrap(1, 2)[1]
    before = [p.detach().clone() for p in tweak.trainable("lora")]

    emptied = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: emptied.append(1))

    ds = ChatDataset(CONVS, tok, max_len=64, verbose=False)
    out = sm.train_lora_layers(ds, steps=len(ds), micro_batch_size=1, macro_batch_size=4,
                               lr=1e-2, debug_interval=1e9)

    assert out["last_loss"] is not None and torch.isfinite(torch.tensor(out["last_loss"]))
    after = tweak.trainable("lora")
    assert any(not torch.equal(b, a.detach()) for b, a in zip(before, after))
    opt_steps = len(ds) // 4
    assert len(emptied) == (opt_steps if device == "mps" else 0)
