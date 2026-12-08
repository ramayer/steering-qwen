"""Loading a model into MLX, with Qwen4's n-gram table kept out of GPU memory.

Qwen4's n-gram table is about a third of the weights (8.3 of the 3-bit build's 22.7 GiB), but each
token reads only 16 of its rows. Loaded into MLX as published, the build exceeds macOS's GPU
working-set limit on a 24 GB Mac (about 18 GB) and the first forward pass fails with
``kIOGPUCommandBufferCallbackErrorOutOfMemory``. So the quantized table heads are memory-mapped from
the safetensors files with numpy instead: rows are gathered there and only those rows are
dequantized in MLX. See runs/qwen4-spikes/NOTES.md §4.
"""

from __future__ import annotations

import gc
import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..mlx_detect import is_mlx_repo  # noqa: F401  (re-exported)

_NP = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32}
_MX = {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}


def model_dir(model_id: str) -> Path:
    """The local directory of a repo id or path (config files only are fetched if missing)."""
    p = Path(model_id)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, allow_patterns=["*.json", "*.jinja"]))


def safetensors_mmap(path: Path) -> dict[str, tuple[np.memmap, str]]:
    """{name: (memmap, safetensors dtype)} for one file, reading only its header."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    out = {}
    for k, v in header.items():
        if k == "__metadata__" or v["dtype"] not in _NP:
            continue
        a, _ = v["data_offsets"]
        out[k] = (np.memmap(path, dtype=_NP[v["dtype"]], mode="r", offset=8 + n + a, shape=tuple(v["shape"])), v["dtype"])
    return out


class MmapQuantizedEmbedding(nn.Module):
    """A ``QuantizedEmbedding`` whose packed table stays in a memory-mapped file. Rows are gathered
    in numpy and only those are dequantized in MLX. The numpy arrays are plain attributes, not MLX
    parameters, so they never reach the GPU or the optimizer."""

    def __init__(self, weight, scales, biases, group_size: int, bits: int, mode: str = "affine"):
        super().__init__()
        self.group_size, self.bits, self.mode = group_size, bits, mode
        self._w, self._s, self._b = weight, scales, biases

    @staticmethod
    def _rows(a, flat):
        arr, dt = a
        x = mx.array(np.ascontiguousarray(arr[flat]))
        return x.view(_MX[dt]) if dt == "BF16" else x

    def __call__(self, idx: mx.array) -> mx.array:
        flat = np.array(idx).reshape(-1)
        out = mx.dequantize(self._rows(self._w, flat), self._rows(self._s, flat), self._rows(self._b, flat),
                            group_size=self.group_size, bits=self.bits)
        return out.reshape(*idx.shape, -1)


def mmap_ngram_tables(model: nn.Module, path: Path, check: bool = True) -> int:
    """Swap each quantized n-gram head for a memory-mapped one, before the weights are read.

    Returns the number of heads swapped: 0 for a model without n-gram tables, or one whose tables
    are not quantized or not stored under the model's own parameter names (e.g. a tiny test model
    converted from transformers' layout); those stay in MLX.
    """
    idx_file = path / "model.safetensors.index.json"
    if idx_file.exists():
        index = json.loads(idx_file.read_text())["weight_map"]
    elif (path / "model.safetensors").exists():
        index = {k: "model.safetensors" for k in safetensors_mmap(path / "model.safetensors")}
    else:
        return 0
    files: dict[str, dict] = {}
    n = 0
    for i, layer in enumerate(model.layers):
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        heads = ple.ple_embedding.ngram_embedding
        for h, emb in enumerate(heads):
            if not isinstance(emb, nn.QuantizedEmbedding):
                return n
            key = f"model.layers.{i}.ple.ple_embedding.ngram_embedding.{h}"
            names = [f"{key}.{p}" for p in ("weight", "scales", "biases")]
            if not all(k in index for k in names):
                return n
            parts = []
            for k in names:
                fn = index[k]
                if fn not in files:
                    files[fn] = safetensors_mmap(path / fn)
                parts.append(files[fn][k])
            new = MmapQuantizedEmbedding(*parts, group_size=emb.group_size, bits=emb.bits,
                                         mode=getattr(emb, "mode", "affine"))
            if check and n == 0:  # the first head, a few rows, against MLX's own loader
                rows = mx.array([[0, 1, min(12345, emb.weight.shape[0] - 1), emb.weight.shape[0] - 1]])
                if not mx.array_equal(new(rows), emb(rows)).item():
                    raise RuntimeError("memory-mapped n-gram rows differ from MLX's loader")
            heads[h] = new
            n += 1
    gc.collect()
    mx.clear_cache()
    return n


def load_mlx_model(model_id: str, mmap_ngrams: bool = True, verbose: bool = True):
    """(hf_tokenizer, tokenizer_wrapper, model, model_dir) for an MLX or transformers repo or path.

    The weights are loaded lazily, the n-gram tables memory-mapped (Qwen4), then evaluated.
    ``hf_tokenizer`` is the transformers tokenizer, so ChatDataset and PreferenceDataset work as is.
    """
    from mlx_lm import load

    model, tokw = load(model_id, lazy=True)
    path = model_dir(model_id)
    n = mmap_ngram_tables(model, path) if mmap_ngrams else 0
    mx.eval(model.parameters())
    if verbose:
        gib = sum(v.nbytes for _, v in nn.utils.tree_flatten(model.parameters())) / 2**30
        extra = f", {n} n-gram heads memory-mapped" if n else ""
        print(f"loaded {model_id} into MLX: {gib:.2f} GiB{extra}")
    return tokw._tokenizer, tokw, model, path
