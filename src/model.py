"""HGTR model: encoder, decoder, generative parameters and Gumbel-Softmax sampler.

This module implements the SGVB + Gumbel-Softmax formulation of HGTR
(paper Section 2.1 and equations (1)-(12)). The variational posterior
factorises as q(Z, S|X) = q(Z|X) q(S|Z) where q(s_t^(i)|·, z_t^(i)) is the
analytic posterior under the prior, sampled with the Gumbel-Softmax
relaxation to remain differentiable.

Shapes used throughout:
    B = batch size
    T = sequence length
    D = observation dim
    h = max hierarchy depth (layers indexed 0..h)
    K(i) = number of clusters at layer i
    d(i) = d0 * 2^(i-1) for i >= 1, d(0) = d0
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Encoder & Decoder
# ---------------------------------------------------------------------------


class SequenceFeatureExtractor(nn.Module):
    """BiLSTM feature extractor used by the encoder."""

    def __init__(self, input_dim: int, hidden: int, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.out_dim = 2 * hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats, _ = self.lstm(x)
        return feats  # (B, T, 2*hidden)


class Encoder(nn.Module):
    """Encoder g_phi producing per-layer Gaussian posteriors q(z_t^(i)|X).

    Implements equation (4) of the paper.
    """

    def __init__(
        self,
        feature_dim: int,
        layer_dims: List[int],
        hidden: int = 64,
    ):
        super().__init__()
        self.layer_dims = layer_dims
        self.feature_extractor = SequenceFeatureExtractor(feature_dim, hidden)
        feat_dim = self.feature_extractor.out_dim
        self.mu_heads = nn.ModuleList([nn.Linear(feat_dim, d) for d in layer_dims])
        self.logvar_heads = nn.ModuleList([nn.Linear(feat_dim, d) for d in layer_dims])

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        feats = self.feature_extractor(x)
        mus, logvars = [], []
        for mu_h, lv_h in zip(self.mu_heads, self.logvar_heads):
            mus.append(mu_h(feats))
            logvars.append(torch.clamp(lv_h(feats), min=-8.0, max=8.0))
        return mus, logvars


class Decoder(nn.Module):
    """Decoder f_theta mapping concatenated z_t to observation parameters."""

    def __init__(self, d_total: int, feature_dim: int, hidden: int = 64, data_type: str = "real"):
        super().__init__()
        if data_type not in ("real", "binary"):
            raise ValueError(f"Unknown data_type {data_type!r}")
        self.data_type = data_type
        self.feature_dim = feature_dim
        out_dim = 2 * feature_dim if data_type == "real" else feature_dim
        self.net = nn.Sequential(
            nn.Linear(d_total, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.net(z)
        if self.data_type == "real":
            mu, logvar = out.split(self.feature_dim, dim=-1)
            return {"mu": mu, "logvar": torch.clamp(logvar, min=-8.0, max=8.0)}
        return {"logits": out}


# ---------------------------------------------------------------------------
# Generative parameters of the hierarchical Markov chain & Gaussian emission
# ---------------------------------------------------------------------------


class GenerativeParams(nn.Module):
    """Learnable parameters of the hierarchical generative process.

    Stored as logits / log-variances for numerical stability. Helper methods
    return the corresponding probability simplices and Gaussian parameters.
    """

    def __init__(self, K_list: List[int], layer_dims: List[int]):
        super().__init__()
        self.K_list = list(K_list)
        self.h = len(K_list) - 1
        self.layer_dims = list(layer_dims)

        K0 = K_list[0]
        self.B_root_logits = nn.Parameter(torch.zeros(K0))
        self.A_root_logits = nn.Parameter(torch.zeros(K0, K0))

        self.B_logits = nn.ParameterList()
        self.A_logits = nn.ParameterList()
        for i in range(1, self.h + 1):
            self.B_logits.append(nn.Parameter(torch.zeros(K_list[i - 1], K_list[i])))
            self.A_logits.append(nn.Parameter(torch.zeros(K_list[i - 1], K_list[i], K_list[i])))

        self.mu = nn.ParameterList()
        self.log_sigma2 = nn.ParameterList()
        for i, (K, d) in enumerate(zip(K_list, layer_dims)):
            self.mu.append(nn.Parameter(torch.randn(K, d) * 0.5))
            self.log_sigma2.append(nn.Parameter(torch.zeros(K, d)))

    def log_B_root(self) -> torch.Tensor:
        return F.log_softmax(self.B_root_logits, dim=-1)

    def log_A_root(self) -> torch.Tensor:
        return F.log_softmax(self.A_root_logits, dim=-1)

    def log_B(self, i: int) -> torch.Tensor:
        """log B^(i) of shape (K(i-1), K(i)), normalised over the last dim."""
        return F.log_softmax(self.B_logits[i - 1], dim=-1)

    def log_A(self, i: int) -> torch.Tensor:
        """log A^(i) of shape (K(i-1), K(i), K(i)), normalised over the last dim."""
        return F.log_softmax(self.A_logits[i - 1], dim=-1)

    def gaussian_params(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.mu[i], torch.clamp(self.log_sigma2[i], min=-8.0, max=8.0)


# ---------------------------------------------------------------------------
# Hierarchical Gumbel-Softmax sampler
# ---------------------------------------------------------------------------


def _gaussian_log_prob_per_state(
    z: torch.Tensor, mu_p: torch.Tensor, log_sigma2_p: torch.Tensor
) -> torch.Tensor:
    """log p(z | s = k) for each cluster k, fully summed over the latent dim.

    Args:
        z: (B, T, d)
        mu_p: (K, d)
        log_sigma2_p: (K, d)

    Returns:
        Tensor of shape (B, T, K).
    """
    var_p = torch.exp(log_sigma2_p)                 # (K, d)
    diff = z.unsqueeze(2) - mu_p.unsqueeze(0).unsqueeze(0)  # (B, T, K, d)
    sq = (diff ** 2) / var_p.unsqueeze(0).unsqueeze(0)      # (B, T, K, d)
    log_var_sum = log_sigma2_p.sum(dim=-1).unsqueeze(0).unsqueeze(0)  # (1, 1, K)
    d = z.shape[-1]
    return -0.5 * (d * LOG_2PI + log_var_sum + sq.sum(dim=-1))


class HierarchicalGumbelSampler(nn.Module):
    """Recursive Gumbel-Softmax sampler over hierarchy and time.

    Given the encoder outputs `mus`, `logvars` (per layer) and the generative
    parameters, this module samples `z_t^(i)` via the standard reparameterisation
    and `s_t^(i)` via Gumbel-Softmax with logits

        logits_t^(i)(k) = log p(s = k | .) + log p(z_t^(i) | s = k)

    where the prior conditional ``p(s|·)`` is computed from already-sampled
    soft samples at the parent layer (i-1, same t) and the previous timestep
    (same i, t-1) following equation (11) of the paper. ``log_marginal_t^(i)
    = logsumexp_s logits_t^(i)`` is recorded for the ELBO.
    """

    def __init__(self, K_list: List[int], layer_dims: List[int], tau: float = 1.0):
        super().__init__()
        self.K_list = list(K_list)
        self.h = len(K_list) - 1
        self.layer_dims = list(layer_dims)
        self.tau = float(tau)

    def set_tau(self, tau: float) -> None:
        self.tau = float(tau)

    @staticmethod
    def _safe_log(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        return torch.log(p.clamp(min=eps))

    def forward(
        self,
        mus: List[torch.Tensor],
        logvars: List[torch.Tensor],
        gen: GenerativeParams,
    ) -> Dict[str, List[torch.Tensor]]:
        B, T, _ = mus[0].shape
        device = mus[0].device

        # 1. Reparameterise z_t^(i) (independent across (t, i)).
        z_samples: List[torch.Tensor] = []
        for mu, logvar in zip(mus, logvars):
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z_samples.append(mu + std * eps)

        # 2. Recursively sample s_t^(i) top-down (i=0..h), then over time.
        s_hat: List[torch.Tensor] = []
        log_marginals: List[torch.Tensor] = []
        q_logits_list: List[torch.Tensor] = []

        for i in range(self.h + 1):
            K_i = self.K_list[i]
            mu_p_i, log_sigma2_p_i = gen.gaussian_params(i)
            log_pz_given_s = _gaussian_log_prob_per_state(z_samples[i], mu_p_i, log_sigma2_p_i)
            # log_pz_given_s: (B, T, K_i)

            s_per_t: List[torch.Tensor] = []
            log_marg_per_t: List[torch.Tensor] = []
            logits_per_t: List[torch.Tensor] = []

            prev_s_same_layer: torch.Tensor = mus[0].new_zeros(B, K_i)  # placeholder

            for t in range(T):
                log_p_prior = self._compute_log_prior(
                    i=i,
                    t=t,
                    B=B,
                    K_i=K_i,
                    device=device,
                    s_hat_parent=s_hat[i - 1] if i > 0 else None,
                    s_hat_prev=prev_s_same_layer if t > 0 else None,
                    gen=gen,
                )  # (B, K_i)

                logits = log_p_prior + log_pz_given_s[:, t, :]  # (B, K_i)
                log_marg = torch.logsumexp(logits, dim=-1)       # (B,)
                s_hat_t = F.gumbel_softmax(logits, tau=self.tau, hard=False, dim=-1)  # (B, K_i)

                s_per_t.append(s_hat_t)
                log_marg_per_t.append(log_marg)
                logits_per_t.append(logits)
                prev_s_same_layer = s_hat_t

            s_hat_i = torch.stack(s_per_t, dim=1)        # (B, T, K_i)
            log_marg_i = torch.stack(log_marg_per_t, 1)  # (B, T)
            logits_i = torch.stack(logits_per_t, dim=1)  # (B, T, K_i)
            s_hat.append(s_hat_i)
            log_marginals.append(log_marg_i)
            q_logits_list.append(logits_i)

        return {
            "z": z_samples,
            "s_hat": s_hat,
            "log_marginals": log_marginals,
            "q_logits": q_logits_list,
        }

    def _compute_log_prior(
        self,
        i: int,
        t: int,
        B: int,
        K_i: int,
        device: torch.device,
        s_hat_parent: torch.Tensor,
        s_hat_prev: torch.Tensor,
        gen: GenerativeParams,
    ) -> torch.Tensor:
        """Compute log p(s'|·) of shape (B, K(i)) for one (i, t)."""
        if i == 0 and t == 0:
            return gen.log_B_root().unsqueeze(0).expand(B, -1)

        if i == 0 and t > 0:
            # log p(s'|·) = logsumexp_k (log s_prev[k] + log A*[k, s'])
            log_s_prev = self._safe_log(s_hat_prev)                  # (B, K0)
            log_A_root = gen.log_A_root()                            # (K0, K0)
            return torch.logsumexp(
                log_s_prev.unsqueeze(-1) + log_A_root.unsqueeze(0),
                dim=1,
            )

        if i > 0 and t == 0:
            # log p(s'|·) = logsumexp_k (log s_parent[k] + log B^(i)[k, s'])
            log_s_parent = self._safe_log(s_hat_parent[:, t, :])     # (B, K_im1)
            log_B_i = gen.log_B(i)                                   # (K_im1, K_i)
            return torch.logsumexp(
                log_s_parent.unsqueeze(-1) + log_B_i.unsqueeze(0),
                dim=1,
            )

        # i > 0 and t > 0: log p(s'|·) = logsumexp over (k', k'') of
        #     log s_parent[k''] + log s_prev[k'] + log A^(i)[k'', k', s']
        log_s_parent = self._safe_log(s_hat_parent[:, t, :])  # (B, K_im1)
        log_s_prev = self._safe_log(s_hat_prev)               # (B, K_i)
        log_A_i = gen.log_A(i)                                # (K_im1, K_i, K_i)
        # Combine: (B, K_im1, K_i, K_i) flattened over (K_im1, K_i)
        combined = (
            log_s_parent.unsqueeze(-1).unsqueeze(-1)  # (B, K_im1, 1, 1)
            + log_s_prev.unsqueeze(1).unsqueeze(-1)   # (B, 1, K_i, 1)
            + log_A_i.unsqueeze(0)                    # (1, K_im1, K_i, K_i)
        )                                              # (B, K_im1, K_i, K_i)
        K_im1 = log_s_parent.shape[-1]
        K_prev = log_s_prev.shape[-1]
        flat = combined.reshape(B, K_im1 * K_prev, K_i)
        return torch.logsumexp(flat, dim=1)                   # (B, K_i)


# ---------------------------------------------------------------------------
# Top-level HGTR module
# ---------------------------------------------------------------------------


@dataclass
class HGTROutput:
    mus: List[torch.Tensor]
    logvars: List[torch.Tensor]
    z: List[torch.Tensor]
    z_concat: torch.Tensor
    decoded: Dict[str, torch.Tensor]
    s_hat: List[torch.Tensor]
    log_marginals: List[torch.Tensor]
    q_logits: List[torch.Tensor]


class HGTR(nn.Module):
    """Hierarchical Granularity Transition Representation model with Gumbel-Softmax."""

    def __init__(
        self,
        feature_dim: int,
        K_list: List[int],
        d0: int,
        enc_hidden: int = 64,
        dec_hidden: int = 64,
        data_type: str = "real",
        tau: float = 1.0,
    ):
        super().__init__()
        if len(K_list) < 1:
            raise ValueError("K_list must contain at least one entry (root layer)")
        self.K_list = list(K_list)
        self.h = len(K_list) - 1
        self.d0 = d0
        self.feature_dim = feature_dim
        self.data_type = data_type

        #self.layer_dims = [d0] + [d0 * (2 ** (i - 1)) for i in range(1, self.h + 1)]
        self.layer_dims = [d0] * (self.h + 1)
        self.d_total = sum(self.layer_dims)

        self.encoder = Encoder(feature_dim, self.layer_dims, hidden=enc_hidden)
        self.decoder = Decoder(self.d_total, feature_dim, hidden=dec_hidden, data_type=data_type)
        self.gen = GenerativeParams(self.K_list, self.layer_dims)
        self.sampler = HierarchicalGumbelSampler(self.K_list, self.layer_dims, tau=tau)

    def set_tau(self, tau: float) -> None:
        self.sampler.set_tau(tau)

    def forward(self, x: torch.Tensor) -> HGTROutput:
        mus, logvars = self.encoder(x)
        sample = self.sampler(mus, logvars, self.gen)
        z = sample["z"]
        z_concat = torch.cat(z, dim=-1)
        decoded = self.decoder(z_concat)
        return HGTROutput(
            mus=mus,
            logvars=logvars,
            z=z,
            z_concat=z_concat,
            decoded=decoded,
            s_hat=sample["s_hat"],
            log_marginals=sample["log_marginals"],
            q_logits=sample["q_logits"],
        )


__all__ = [
    "Encoder",
    "Decoder",
    "GenerativeParams",
    "HierarchicalGumbelSampler",
    "HGTR",
    "HGTROutput",
]
