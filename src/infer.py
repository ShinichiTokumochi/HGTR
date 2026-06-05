"""Inference: produce posterior latent and cluster sequences from a trained HGTR."""

from __future__ import annotations

import json
import os
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import HGTR
from .utils import ensure_dir


def _move(batch, device):
    if isinstance(batch, (list, tuple)):
        batch = batch[0]
    return batch.to(device, non_blocking=True)


def run_inference(
    model: HGTR,
    loader: DataLoader,
    device: torch.device,
    out_dir: str,
    save_npz_name: str = "infer.npz",
    save_summary_name: str = "infer_summary.json",
) -> dict:
    """Run inference and save per-sequence latents, beliefs, and reconstructions."""

    ensure_dir(out_dir)
    model = model.to(device)
    model.eval()

    all_x: List[np.ndarray] = []
    all_recon_mu: List[np.ndarray] = []
    all_z_mean: List[np.ndarray] = []
    qN_per_layer: List[List[np.ndarray]] = [[] for _ in range(model.h + 1)]
    cluster_per_layer: List[List[np.ndarray]] = [[] for _ in range(model.h + 1)]

    with torch.no_grad():
        for batch in loader:
            x = _move(batch, device)
            out = model(x, sample=False)
            all_x.append(x.cpu().numpy())

            if model.data_type == "real":
                recon = out.decoded["mu"]
            else:
                recon = torch.sigmoid(out.decoded["logits"])
            all_recon_mu.append(recon.cpu().numpy())

            z_concat = out.z_concat.cpu().numpy()
            all_z_mean.append(z_concat)

            for i, qn in enumerate(out.qN):
                qN_per_layer[i].append(qn.cpu().numpy())
                cluster_per_layer[i].append(qn.argmax(dim=-1).cpu().numpy())

    payload = {
        "x": np.concatenate(all_x, axis=0),
        "recon": np.concatenate(all_recon_mu, axis=0),
        "z_mean_concat": np.concatenate(all_z_mean, axis=0),
    }
    for i in range(model.h + 1):
        payload[f"qN_layer{i}"] = np.concatenate(qN_per_layer[i], axis=0)
        payload[f"clusters_layer{i}"] = np.concatenate(cluster_per_layer[i], axis=0)

    npz_path = os.path.join(out_dir, save_npz_name)
    np.savez_compressed(npz_path, **payload)

    summary = {
        "n_sequences": int(payload["x"].shape[0]),
        "seq_len": int(payload["x"].shape[1]),
        "feature_dim": int(payload["x"].shape[2]),
        "h": model.h,
        "K_list": model.K_list,
        "layer_dims": model.layer_dims,
        "data_type": model.data_type,
        "saved_keys": sorted(payload.keys()),
    }
    summary_path = os.path.join(out_dir, save_summary_name)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return {"npz": npz_path, "summary": summary_path, "summary_obj": summary}


__all__ = ["run_inference"]
