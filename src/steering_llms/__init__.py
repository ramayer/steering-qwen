"""Steer Qwen3.5 by adding single-neuron ``down_proj`` directions to the residual stream."""

import os

# Must be set before torch is imported: lets any op MPS lacks run on CPU instead of erroring.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from .generate import chat  # noqa: E402
from .model import DEFAULT_MODEL, find_layers, load_model, pick_device  # noqa: E402
from .steer import CALIB, Spec, Steerer  # noqa: E402
#from .lora_steerable_qwen import get_neuron_values,add_hook_steer,LoRATweak,ChatDataset,SteeredModel

from .lora import LoRATweak, combine_lora_tweak_state
from .data import ChatDataset
from .steer import SteeredModel
from .model import load_qwen, find_decoder_layers, free_cuda_memory


def open_steered(model_id: str = DEFAULT_MODEL, **kwargs):
    """A steerable model for ``model_id``: ``SteeredModel`` (torch) for a transformers repo,
    ``steering_llms.mlx.MLXSteeredModel`` for an MLX one (``mlx-community/...``; needs
    ``uv sync --extra mlx`` on macOS). Both have the methods the notebooks use."""
    from .mlx_detect import is_mlx_repo

    if is_mlx_repo(model_id):
        from .mlx import MLXSteeredModel

        return MLXSteeredModel(model_id, **kwargs)
    return SteeredModel(model_id, **kwargs)


all__ = [
    "CALIB",
    "DEFAULT_MODEL",
    "Spec",
    "Steerer",
    "chat",
    "find_layers",
    "load_model",
    "pick_device",
    #"add_hook_steer",
    "LoRATweak",
    "combine_lora_tweak_state",
    "ChatDataset",
    "SteeredModel",
    "load_qwen",
    "find_decoder_layers",
    "free_cuda_memory",
]
