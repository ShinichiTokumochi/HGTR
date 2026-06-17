"""Inference: produce posterior latents, soft samples, and discrete cluster codes."""

from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import HGTR, _gaussian_log_prob_per_state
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
    tau: Optional[float] = None,
    save_npz_name: str = "infer.npz",
    save_summary_name: str = "infer_summary.json",
) -> dict:
    """Run inference and save per-sequence latents, beliefs, and reconstructions.

    The returned NPZ contains:
        - ``x``                : input observations ``(N, T, D)``
        - ``recon``            : decoder output (mean for real, sigmoid for binary)
        - ``z_mean_concat``    : concatenated z samples ``(N, T, d_total)``
        - ``s_hat_layer{i}``   : Gumbel-Softmax soft samples ``(N, T, K(i))``
        - ``q_probs_layer{i}`` : exact ``q(s|·, z) = softmax(q_logits)`` ``(N, T, K(i))``
        - ``clusters_layer{i}``: ``argmax`` of ``q_probs_layer{i}`` (integer codes)
        - ``log_pz_given_s_layer{i}``: log-likelihood ``log p(z|s=k)`` ``(N, T, K(i))``
        - ``clusters_likelihood_layer{i}``: ``argmax`` of ``log_pz_given_s_layer{i}``
    """

    ensure_dir(out_dir)
    model = model.to(device)
    model.eval()
    if tau is not None:
        model.set_tau(float(tau))

    all_x: List[np.ndarray] = []
    all_recon: List[np.ndarray] = []
    all_z_concat: List[np.ndarray] = []
    s_hat_per_layer: List[List[np.ndarray]] = [[] for _ in range(model.h + 1)]
    q_probs_per_layer: List[List[np.ndarray]] = [[] for _ in range(model.h + 1)]
    clusters_per_layer: List[List[np.ndarray]] = [[] for _ in range(model.h + 1)]
    log_pz_per_layer: List[List[np.ndarray]] = [[] for _ in range(model.h + 1)]
    clusters_likelihood_per_layer: List[List[np.ndarray]] = [[] for _ in range(model.h + 1)]

    with torch.no_grad():
        for batch in loader:
            x = _move(batch, device)
            out = model(x)

            all_x.append(x.cpu().numpy())
            if model.data_type == "real":
                recon = out.decoded["mu"]
            else:
                recon = torch.sigmoid(out.decoded["logits"])
            all_recon.append(recon.cpu().numpy())
            all_z_concat.append(out.z_concat.cpu().numpy())

            for i in range(model.h + 1):
                s_hat_per_layer[i].append(out.s_hat[i].cpu().numpy())
                q_probs = F.softmax(out.q_logits[i], dim=-1)
                q_probs_per_layer[i].append(q_probs.cpu().numpy())
                clusters_per_layer[i].append(q_probs.argmax(dim=-1).cpu().numpy())

                mu_p_i, log_sigma2_p_i = model.gen.gaussian_params(i)
                log_pz = _gaussian_log_prob_per_state(out.z[i], mu_p_i, log_sigma2_p_i)
                log_pz_per_layer[i].append(log_pz.cpu().numpy())
                clusters_likelihood_per_layer[i].append(log_pz.argmax(dim=-1).cpu().numpy())

    payload = {
        "x": np.concatenate(all_x, axis=0),
        "recon": np.concatenate(all_recon, axis=0),
        "z_mean_concat": np.concatenate(all_z_concat, axis=0),
    }
    for i in range(model.h + 1):
        payload[f"s_hat_layer{i}"] = np.concatenate(s_hat_per_layer[i], axis=0)
        payload[f"q_probs_layer{i}"] = np.concatenate(q_probs_per_layer[i], axis=0)
        payload[f"clusters_layer{i}"] = np.concatenate(clusters_per_layer[i], axis=0)
        payload[f"log_pz_given_s_layer{i}"] = np.concatenate(log_pz_per_layer[i], axis=0)
        payload[f"clusters_likelihood_layer{i}"] = np.concatenate(
            clusters_likelihood_per_layer[i], axis=0
        )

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
        "tau_used": float(model.sampler.tau),
        "saved_keys": sorted(payload.keys()),
    }
    summary_path = os.path.join(out_dir, save_summary_name)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return {"npz": npz_path, "summary": summary_path, "summary_obj": summary}


__all__ = ["run_inference"]
