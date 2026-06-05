"""Data loading and synthetic data generation for HGTR.

This module exposes:
    - load_dataset(path, fmt='auto'): Load (N, T, D) tensor from .csv/.npy/.npz.
    - generate_synthetic_hierarchical(...): Generate toy time series following
      the HGTR generative process (paper Section 2).
    - TimeSeriesDataset / make_dataloader: PyTorch Dataset and DataLoader
      helpers used by run.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


DataType = Literal["real", "binary"]


@dataclass
class DatasetBundle:
    """Container returned to run.py / training code."""

    data: torch.Tensor  # (N, T, D), float
    data_type: DataType
    feature_dim: int
    seq_len: int


def _infer_format(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".npy",):
        return "npy"
    if ext in (".npz",):
        return "npz"
    if ext in (".csv", ".tsv", ".txt"):
        return "csv"
    raise ValueError(f"Cannot infer format from extension: {ext!r}")


def load_dataset(
    path: str,
    fmt: str = "auto",
    data_type: DataType = "real",
    seq_len: Optional[int] = None,
) -> DatasetBundle:
    """Load a time-series dataset from disk.

    Supported layouts:
        - .npy: a 2-D array (T, D) treated as a single sequence, or a 3-D
          array (N, T, D).
        - .npz: must contain key 'data' with 2-D or 3-D layout. Optionally
          'data_type' as a 0-d unicode array overrides the argument.
        - .csv: rows are time steps, columns are features. The whole CSV is
          treated as a single sequence and (optionally) split into chunks of
          length ``seq_len`` along the time axis.
    """

    fmt = _infer_format(path) if fmt == "auto" else fmt

    if fmt == "npy":
        arr = np.load(path)
    elif fmt == "npz":
        with np.load(path, allow_pickle=False) as f:
            if "data" not in f:
                raise KeyError(f"NPZ file {path!r} must contain key 'data'")
            arr = f["data"]
            if "data_type" in f:
                data_type = str(f["data_type"])  # type: ignore[assignment]
    elif fmt == "csv":
        sep = "\t" if path.lower().endswith(".tsv") else ","
        arr = np.loadtxt(path, delimiter=sep, ndmin=2)
    else:
        raise ValueError(f"Unsupported format: {fmt!r}")

    arr = np.asarray(arr, dtype=np.float32)

    if arr.ndim == 2:
        T, D = arr.shape
        if seq_len is not None and seq_len > 0 and T > seq_len:
            n_chunks = T // seq_len
            arr = arr[: n_chunks * seq_len].reshape(n_chunks, seq_len, D)
        else:
            arr = arr[None, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"Loaded array must be 2-D or 3-D, got shape {arr.shape}")

    tensor = torch.from_numpy(np.ascontiguousarray(arr))
    return DatasetBundle(
        data=tensor,
        data_type=data_type,
        feature_dim=tensor.shape[-1],
        seq_len=tensor.shape[-2],
    )


def _stochastic_matrix(rng: np.random.Generator, shape: Tuple[int, ...], alpha: float = 1.0) -> np.ndarray:
    """Return a stochastic array whose last dimension sums to 1."""
    raw = rng.dirichlet(np.full(shape[-1], alpha), size=shape[:-1])
    return raw.astype(np.float32)


def generate_synthetic_hierarchical(
    n_sequences: int = 64,
    seq_len: int = 30,
    feature_dim: int = 8,
    h: int = 2,
    K_list: Optional[List[int]] = None,
    d0: int = 4,
    data_type: DataType = "real",
    seed: int = 0,
) -> DatasetBundle:
    """Generate synthetic data following the HGTR generative process.

    The hierarchical Markov chain is sampled, Gaussian latents per layer are
    drawn, concatenated, and pushed through a randomly initialised MLP
    decoder to produce the observation. Mainly intended as a smoke-test
    dataset and as a reference implementation of the generative model.
    """

    if K_list is None:
        K_list = [4] * (h + 1)
    if len(K_list) != h + 1:
        raise ValueError(f"K_list length must be h+1={h+1}, got {len(K_list)}")

    rng = np.random.default_rng(seed)

    B_root = _stochastic_matrix(rng, (K_list[0],))
    A_root = _stochastic_matrix(rng, (K_list[0], K_list[0]))
    B_layers = [None]
    A_layers = [None]
    for i in range(1, h + 1):
        B_layers.append(_stochastic_matrix(rng, (K_list[i - 1], K_list[i])))
        A_layers.append(_stochastic_matrix(rng, (K_list[i - 1], K_list[i], K_list[i])))

    layer_dims = [d0] + [d0 * (2 ** (i - 1)) for i in range(1, h + 1)]
    d_total = sum(layer_dims)

    mu_layers = []
    sigma_layers = []
    for i in range(h + 1):
        mu = rng.standard_normal((K_list[i], layer_dims[i])).astype(np.float32) * 2.0
        sigma = np.exp(rng.uniform(-1.0, 0.5, size=(K_list[i], layer_dims[i]))).astype(np.float32)
        mu_layers.append(mu)
        sigma_layers.append(sigma)

    hidden = max(32, 2 * d_total)
    W1 = rng.standard_normal((d_total, hidden)).astype(np.float32) / np.sqrt(d_total)
    b1 = rng.standard_normal((hidden,)).astype(np.float32) * 0.1
    W2 = rng.standard_normal((hidden, feature_dim)).astype(np.float32) / np.sqrt(hidden)
    b2 = rng.standard_normal((feature_dim,)).astype(np.float32) * 0.1

    def decode(z: np.ndarray) -> np.ndarray:
        h1 = np.tanh(z @ W1 + b1)
        return h1 @ W2 + b2

    sequences = np.zeros((n_sequences, seq_len, feature_dim), dtype=np.float32)
    for n in range(n_sequences):
        states = np.zeros((seq_len, h + 1), dtype=np.int64)
        for t in range(seq_len):
            if t == 0:
                states[t, 0] = rng.choice(K_list[0], p=B_root)
            else:
                states[t, 0] = rng.choice(K_list[0], p=A_root[states[t - 1, 0]])
            for i in range(1, h + 1):
                parent = states[t, i - 1]
                if t == 0:
                    states[t, i] = rng.choice(K_list[i], p=B_layers[i][parent])
                else:
                    prev = states[t - 1, i]
                    states[t, i] = rng.choice(K_list[i], p=A_layers[i][parent, prev])

        for t in range(seq_len):
            zs = []
            for i in range(h + 1):
                k = states[t, i]
                z = rng.standard_normal(layer_dims[i]).astype(np.float32)
                z = z * sigma_layers[i][k] + mu_layers[i][k]
                zs.append(z)
            z_full = np.concatenate(zs, axis=0)
            mean = decode(z_full)
            if data_type == "binary":
                p = 1.0 / (1.0 + np.exp(-mean))
                sequences[n, t] = (rng.uniform(size=feature_dim) < p).astype(np.float32)
            else:
                sequences[n, t] = mean + rng.standard_normal(feature_dim).astype(np.float32) * 0.1

    tensor = torch.from_numpy(sequences)
    return DatasetBundle(
        data=tensor,
        data_type=data_type,
        feature_dim=feature_dim,
        seq_len=seq_len,
    )


class TimeSeriesDataset(Dataset):
    """Wraps an (N, T, D) tensor as a PyTorch Dataset."""

    def __init__(self, data: torch.Tensor):
        if data.ndim != 3:
            raise ValueError(f"Expected 3-D (N, T, D), got shape {tuple(data.shape)}")
        self.data = data.float()

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]


def make_dataloader(
    bundle: DatasetBundle,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    dataset = TimeSeriesDataset(bundle.data)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
    )


__all__ = [
    "DatasetBundle",
    "DataType",
    "TimeSeriesDataset",
    "load_dataset",
    "generate_synthetic_hierarchical",
    "make_dataloader",
]
