"""Utility helpers shared across the HGTR codebase."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
import torch


@dataclass
class Config:
    """Run-wide configuration shared by training and inference."""

    # Hierarchy / latent dimensionality
    h: int = 2
    K_list: List[int] = field(default_factory=lambda: [8, 4, 2])
    d0: int = 4

    # Encoder / decoder / belief net hidden size
    enc_hidden: int = 64
    belief_hidden: int = 64
    dec_hidden: int = 64

    # Optimisation
    lr: float = 1e-3
    epochs: int = 20
    batch_size: int = 16
    grad_clip: float = 5.0
    lambda_cvm: float = 1.0
    n_mc_samples: int = 1

    # Data
    data_type: str = "real"
    feature_dim: int = 8
    seq_len: int = 30

    # Bookkeeping
    seed: int = 0
    device: str = "auto"
    out_dir: str = "outputs"

    def layer_dims(self) -> List[int]:
        """Latent dimensions per layer following d(i) = d0 * 2^(i-1) (i>=1)."""
        dims = [self.d0]
        for i in range(1, self.h + 1):
            dims.append(self.d0 * (2 ** (i - 1)))
        return dims

    @property
    def d_total(self) -> int:
        return sum(self.layer_dims())

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_checkpoint(path: str, model: torch.nn.Module, config: Config, extra: Optional[dict] = None) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    payload = {
        "model_state": model.state_dict(),
        "config": config.to_dict(),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_checkpoint(path: str, map_location: Optional[str] = None) -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


__all__ = [
    "Config",
    "set_seed",
    "get_device",
    "ensure_dir",
    "save_checkpoint",
    "load_checkpoint",
]
