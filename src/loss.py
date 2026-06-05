"""HGTR variational free energy and CVM consistency losses.

Implements equation (6) of the paper as a sum of the standard ELBO-style
terms (reconstruction, KL on z, KL on s) plus the entropy of the
cluster-variation-method posterior. Also provides the marginal consistency
penalty L_CVM that enforces the shared-state constraints across qN, qH,
qV, qC.

Sign convention: we MINIMISE the returned ``vfe`` value, i.e.
    vfe = -E_q[log p(X|Z)] - E_q[log p(Z|S)] - E_q[log p(S)]
          + E_q[log q(Z|X)] + E_q[log q(S|X)]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F

from .model import GenerativeParams, HGTROutput


LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def compute_nu(T: int, h: int, device: torch.device) -> torch.Tensor:
    """Compute ν(t, i) of equation (5) using 0-indexed t (0..T-1)."""
    nu = torch.full((T, h + 1), 2.0, device=device)
    for t in range(T):
        for i in range(h + 1):
            if t == T - 1 and i == h:
                nu[t, i] = 0.0
            elif (t == T - 1 and i < h) or (t < T - 1 and i == h) or (t == 0 and i == 0):
                nu[t, i] = 1.0
    return nu


def _safe_log(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.log(p.clamp(min=eps))


# ---------------------------------------------------------------------------
# Individual terms of the ELBO / VFE
# ---------------------------------------------------------------------------


def reconstruction_term(x: torch.Tensor, decoded: Dict[str, torch.Tensor], data_type: str) -> torch.Tensor:
    """Return E_q[log p(X|Z)] approximated with a single reparameterised sample.

    Returned tensor has shape (B,): per-sequence reconstruction log-likelihood.
    """
    if data_type == "real":
        mu = decoded["mu"]
        logvar = decoded["logvar"]
        # log N(x; mu, exp(logvar)) summed over (T, D)
        ll = -0.5 * (LOG_2PI + logvar + (x - mu) ** 2 / torch.exp(logvar))
        return ll.sum(dim=(-1, -2))
    if data_type == "binary":
        logits = decoded["logits"]
        ll = -F.binary_cross_entropy_with_logits(logits, x, reduction="none")
        return ll.sum(dim=(-1, -2))
    raise ValueError(f"Unknown data_type {data_type!r}")


def log_p_z_given_s(
    mus_q: List[torch.Tensor],
    logvars_q: List[torch.Tensor],
    qN: List[torch.Tensor],
    gen: GenerativeParams,
) -> torch.Tensor:
    """E_q[log p(Z|S)] following equation (10).

    Returns tensor (B,) summed over (t, i, j).
    """
    out = mus_q[0].new_zeros(mus_q[0].shape[0])
    for i in range(len(mus_q)):
        mu_q = mus_q[i]            # (B, T, d)
        logvar_q = logvars_q[i]     # (B, T, d)
        var_q = torch.exp(logvar_q)
        mu_p, log_sigma2_p = gen.gaussian_params(i)  # (K, d)
        var_p = torch.exp(log_sigma2_p)              # (K, d)

        # Expand for broadcasting: (B, T, 1, d) vs (1, 1, K, d)
        mu_q_e = mu_q.unsqueeze(2)
        var_q_e = var_q.unsqueeze(2)
        mu_p_e = mu_p.unsqueeze(0).unsqueeze(0)
        var_p_e = var_p.unsqueeze(0).unsqueeze(0)
        log_sigma2_p_e = log_sigma2_p.unsqueeze(0).unsqueeze(0)

        # log N(z|s=k) per dim: -0.5 log(2π) - 0.5 log σ²_p - 0.5 (σ²_q + (μ_q - μ_p)²) / σ²_p
        per_dim = -0.5 * (
            LOG_2PI
            + log_sigma2_p_e
            + (var_q_e + (mu_q_e - mu_p_e) ** 2) / var_p_e
        )
        # (B, T, K, d) -> (B, T, K)
        per_state = per_dim.sum(dim=-1)
        # weight by qN[i] shape (B, T, K) and sum over (T, K)
        weighted = (qN[i] * per_state).sum(dim=(-1, -2))  # (B,)
        out = out + weighted
    return out


def log_p_s(
    qN: List[torch.Tensor],
    qH: torch.Tensor,
    qV: List[torch.Tensor],
    qC: List[torch.Tensor],
    gen: GenerativeParams,
) -> torch.Tensor:
    """E_q[log p(S)] following equation (12). Returns (B,)."""
    h = gen.h
    out = qN[0].new_zeros(qN[0].shape[0])

    # Term 1: root initial: sum_k qN[0][:, 0, k] * log B*_k
    log_B_root = gen.log_B_root()  # (K0,)
    out = out + (qN[0][:, 0, :] * log_B_root.unsqueeze(0)).sum(dim=-1)

    # Term 2: per-layer initial conditional on parent
    # qV[i-1] has shape (B, K(i), K(i-1)); log_B(i) shape (K(i-1), K(i))
    for i in range(1, h + 1):
        log_B_i = gen.log_B(i)  # (K_im1, K_i)
        qv = qV[i - 1]          # (B, K_i, K_im1)
        # sum_{k,k'} qv[b,k,k'] * log B^(i)[k',k]
        out = out + torch.einsum("bkj,jk->b", qv, log_B_i)

    # Term 3: root transitions, t=2..T -> qH index 0..T-2
    log_A_root = gen.log_A_root()  # (K0, K0): log A*[k', k]
    if qH.shape[1] > 0:
        # qH shape (B, T-1, K0_cur, K0_prev); log_A_root[k', k]
        out = out + torch.einsum("btkj,jk->b", qH, log_A_root)

    # Term 4: lower-layer transitions, t=2..T -> qC index 0..T-2
    for i in range(1, h + 1):
        log_A_i = gen.log_A(i)   # (K_im1, K_i, K_i): log A^(i)[k'', k', k]
        qc = qC[i - 1]           # (B, T-1, K_i, K_i, K_im1) with dims (cur k, prev k', parent k'')
        if qc.shape[1] > 0:
            out = out + torch.einsum("btkjp,pjk->b", qc, log_A_i)
    return out


def neg_entropy_qZ(logvars_q: List[torch.Tensor]) -> torch.Tensor:
    """E_q[log q(Z|X)] = -H[q(Z|X)] for the per-step Gaussian factorisation.

    Returns (B,). Uses the correct formula (PDF eq (13) has an OCR-style typo
    in the second term; we use the standard Gaussian entropy expression).
    """
    out = logvars_q[0].new_zeros(logvars_q[0].shape[0])
    for logvar in logvars_q:
        d = logvar.shape[-1]
        T = logvar.shape[-2]
        const = -0.5 * d * T * (1.0 + LOG_2PI)
        out = out + const - 0.5 * logvar.sum(dim=(-1, -2))
    return out


def neg_entropy_qS(
    qN: List[torch.Tensor],
    qH: torch.Tensor,
    qV: List[torch.Tensor],
    qC: List[torch.Tensor],
    nu: torch.Tensor,
) -> torch.Tensor:
    """E_q[log q(S|X)] following equation (14). Returns (B,)."""
    out = qN[0].new_zeros(qN[0].shape[0])

    if qC and qC[0].shape[1] > 0:
        for qc in qC:
            out = out + (qc * _safe_log(qc)).sum(dim=(-1, -2, -3, -4))
    if qH.shape[1] > 0:
        out = out + (qH * _safe_log(qH)).sum(dim=(-1, -2, -3))
    for qv in qV:
        out = out + (qv * _safe_log(qv)).sum(dim=(-1, -2))

    # - sum_t sum_i nu(t,i) sum_k qN[i][b,t,k] log qN[i][b,t,k]
    for i, qn in enumerate(qN):
        nu_i = nu[:, i]  # (T,)
        per_step = (qn * _safe_log(qn)).sum(dim=-1)  # (B, T)
        out = out - (nu_i.unsqueeze(0) * per_step).sum(dim=-1)
    return out


# ---------------------------------------------------------------------------
# Top-level VFE and CVM consistency
# ---------------------------------------------------------------------------


@dataclass
class LossOutput:
    total: torch.Tensor
    vfe: torch.Tensor
    cvm: torch.Tensor
    parts: Dict[str, torch.Tensor]


def vfe_loss(
    x: torch.Tensor,
    out: HGTROutput,
    gen: GenerativeParams,
    data_type: str,
) -> Dict[str, torch.Tensor]:
    B, T, _ = x.shape
    device = x.device
    h = len(out.qN) - 1
    nu = compute_nu(T, h, device)

    rec = reconstruction_term(x, out.decoded, data_type)             # (B,)
    log_pzs = log_p_z_given_s(out.mus, out.logvars, out.qN, gen)      # (B,)
    log_ps = log_p_s(out.qN, out.qH, out.qV, out.qC, gen)             # (B,)
    elogq_z = neg_entropy_qZ(out.logvars)                            # (B,)
    elogq_s = neg_entropy_qS(out.qN, out.qH, out.qV, out.qC, nu)      # (B,)

    # L_VFE = -E[log p(X|Z)] - E[log p(Z|S)] - E[log p(S)] + E[log q(Z|X)] + E[log q(S|X)]
    vfe_per_seq = -rec - log_pzs - log_ps + elogq_z + elogq_s
    return {
        "vfe": vfe_per_seq.mean(),
        "rec": rec.mean(),
        "log_pzs": log_pzs.mean(),
        "log_ps": log_ps.mean(),
        "elogq_z": elogq_z.mean(),
        "elogq_s": elogq_s.mean(),
    }


def cvm_consistency_loss(
    qN: List[torch.Tensor],
    qH: torch.Tensor,
    qV: List[torch.Tensor],
    qC: List[torch.Tensor],
) -> torch.Tensor:
    """Penalise marginal mismatches between the CVM beliefs and qN."""

    h = len(qN) - 1
    losses: List[torch.Tensor] = []

    # qH(s_t^(0), s_{t-1}^(0)): marginalise to qN[0][:, 1:]  and qN[0][:, :-1]
    if qH.shape[1] > 0:
        qH_cur = qH.sum(dim=-1)   # (B, T-1, K0) -> q(s_t^(0))
        qH_prev = qH.sum(dim=-2)  # (B, T-1, K0) -> q(s_{t-1}^(0))
        ref_cur = qN[0][:, 1:]    # (B, T-1, K0)
        ref_prev = qN[0][:, :-1]  # (B, T-1, K0)
        losses.append(((qH_cur - ref_cur) ** 2).sum(dim=(-1, -2)).mean())
        losses.append(((qH_prev - ref_prev) ** 2).sum(dim=(-1, -2)).mean())

    # qV[i]: (B, K(i), K(i-1)) -> marginals match qN[i][:, 0] and qN[i-1][:, 0]
    for i in range(1, h + 1):
        qv = qV[i - 1]
        qv_self = qv.sum(dim=-1)      # (B, K_i)
        qv_parent = qv.sum(dim=-2)    # (B, K_im1)
        ref_self = qN[i][:, 0]
        ref_parent = qN[i - 1][:, 0]
        losses.append(((qv_self - ref_self) ** 2).sum(dim=-1).mean())
        losses.append(((qv_parent - ref_parent) ** 2).sum(dim=-1).mean())

    # qC[i]: (B, T-1, K_i_cur, K_i_prev, K_im1_parent)
    for i in range(1, h + 1):
        qc = qC[i - 1]
        if qc.shape[1] == 0:
            continue
        qc_cur = qc.sum(dim=(-1, -2))    # (B, T-1, K_i)
        qc_prev = qc.sum(dim=(-1, -3))   # (B, T-1, K_i)
        qc_parent = qc.sum(dim=(-2, -3)) # (B, T-1, K_im1)
        ref_cur = qN[i][:, 1:]           # (B, T-1, K_i)
        ref_prev = qN[i][:, :-1]         # (B, T-1, K_i)
        ref_parent = qN[i - 1][:, 1:]    # (B, T-1, K_im1)
        losses.append(((qc_cur - ref_cur) ** 2).sum(dim=(-1, -2)).mean())
        losses.append(((qc_prev - ref_prev) ** 2).sum(dim=(-1, -2)).mean())
        losses.append(((qc_parent - ref_parent) ** 2).sum(dim=(-1, -2)).mean())

    if not losses:
        return qN[0].new_zeros(())
    return torch.stack(losses).sum()


def total_loss(
    x: torch.Tensor,
    out: HGTROutput,
    gen: GenerativeParams,
    data_type: str,
    lambda_cvm: float = 1.0,
) -> LossOutput:
    parts = vfe_loss(x, out, gen, data_type)
    cvm = cvm_consistency_loss(out.qN, out.qH, out.qV, out.qC)
    total = parts["vfe"] + lambda_cvm * cvm
    return LossOutput(total=total, vfe=parts["vfe"], cvm=cvm, parts=parts)


__all__ = [
    "compute_nu",
    "vfe_loss",
    "cvm_consistency_loss",
    "total_loss",
    "LossOutput",
]
