"""ELBO loss for HGTR with Gumbel-Softmax discrete sampling.

Implements paper equation (11) under the variational posterior factorisation
``q(Z, S|X) = q(Z|X) q(S|Z)``. After the cancellations in equation (10),
the ELBO reduces to three terms:

    L_ELBO(X) = E_q[log p(X|Z)]
              + H[q(Z|X)]
              + sum_t sum_i log Σ_{s'} p(s'|·) p(z_t^(i) | s')

We MINIMISE ``-L_ELBO``. The third term is the per-(t, i) log marginal that
``HierarchicalGumbelSampler`` records as ``logsumexp(logits)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F

from .model import HGTROutput


LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Individual ELBO terms
# ---------------------------------------------------------------------------


def reconstruction_term(x: torch.Tensor, decoded: Dict[str, torch.Tensor], data_type: str) -> torch.Tensor:
    """E_q[log p(X|Z)] approximated with the single reparameterised z sample.

    Returned tensor has shape (B,): per-sequence reconstruction log-likelihood.
    """
    if data_type == "real":
        mu = decoded["mu"]
        logvar = decoded["logvar"]
        ll = -0.5 * (LOG_2PI + logvar + (x - mu) ** 2 / torch.exp(logvar))
        return ll.sum(dim=(-1, -2))
    if data_type == "binary":
        logits = decoded["logits"]
        ll = -F.binary_cross_entropy_with_logits(logits, x, reduction="none")
        return ll.sum(dim=(-1, -2))
    raise ValueError(f"Unknown data_type {data_type!r}")


def entropy_qZ_term(logvars: List[torch.Tensor]) -> torch.Tensor:
    """+H[q(Z|X)] following equation (11) (sign of equation (17) flipped).

    For an axis-aligned Gaussian N(μ, σ²I) of dimension d:
        H = d/2 (1 + log(2π)) + 1/2 sum_j log σ²_j
    Summed over time steps and layers; returned per-batch as shape (B,).
    """
    out = logvars[0].new_zeros(logvars[0].shape[0])
    for logvar in logvars:
        T = logvar.shape[-2]
        d = logvar.shape[-1]
        const = 0.5 * d * T * (1.0 + LOG_2PI)
        out = out + const + 0.5 * logvar.sum(dim=(-1, -2))
    return out


def log_marginal_term(log_marginals: List[torch.Tensor]) -> torch.Tensor:
    """sum_t sum_i logsumexp_{s'} [log p(s'|·) + log p(z_t^(i)|s')].

    ``log_marginals`` is a list of per-layer (B, T) tensors as produced by
    :class:`HierarchicalGumbelSampler`. The result has shape (B,).
    """
    if not log_marginals:
        raise ValueError("log_marginals must not be empty")
    out = log_marginals[0].new_zeros(log_marginals[0].shape[0])
    for lm in log_marginals:
        out = out + lm.sum(dim=-1)
    return out


# ---------------------------------------------------------------------------
# Top-level ELBO and minimisation target
# ---------------------------------------------------------------------------


@dataclass
class LossOutput:
    total: torch.Tensor
    elbo: torch.Tensor
    rec: torch.Tensor
    entropy_qZ: torch.Tensor
    log_marg_sum: torch.Tensor


def total_loss(x: torch.Tensor, out: HGTROutput, data_type: str) -> LossOutput:
    rec = reconstruction_term(x, out.decoded, data_type)        # (B,)
    h_qz = entropy_qZ_term(out.logvars)                         # (B,)
    log_marg = log_marginal_term(out.log_marginals)             # (B,)

    elbo_per_seq = rec + h_qz + log_marg                        # (B,)
    elbo = elbo_per_seq.mean()
    return LossOutput(
        total=-elbo,
        elbo=elbo,
        rec=rec.mean(),
        entropy_qZ=h_qz.mean(),
        log_marg_sum=log_marg.mean(),
    )


__all__ = [
    "reconstruction_term",
    "entropy_qZ_term",
    "log_marginal_term",
    "total_loss",
    "LossOutput",
]
