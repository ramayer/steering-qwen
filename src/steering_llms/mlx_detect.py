"""Which backend a model id belongs to, without importing MLX (which may not be installed)."""

import json
from pathlib import Path


def is_mlx_repo(model_id: str) -> bool:
    """True for a repo or directory saved in MLX's format: mlx-community, or a config with MLX's
    ``quantization`` key (transformers uses ``quantization_config`` only)."""
    if model_id.startswith("mlx-community/"):
        return True
    cfg = Path(model_id) / "config.json"
    return cfg.exists() and "quantization" in json.loads(cfg.read_text())
