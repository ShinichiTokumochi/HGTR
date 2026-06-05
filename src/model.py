"""HGTR model: encoder, belief networks, decoder, and generative parameters.

This module implements the neural networks that parameterise the variational
posteriors q(Z|X) and q(S|X), as well as the learnable generative parameters
of the hierarchical Markov chain and Gaussian emissions described in the
HGTR paper.

Shapes used throughout:
    B = batch size
    T = sequence length
    D = observation dim
    h = max hierarchy depth (layers indexed 0..h)
    K(i) = number of clusters at layer i
    d(i) = d0 * 2^(i-1) for i >= 1, d(0) = d0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Encoder & Decoder
# ---------------------------------------------------------------------------


class SequenceFeatureExtractor(nn.Module):
    """BiLSTM feature extractor used by both the encoder and belief nets."""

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

    Implements equation (2) of the paper.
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
# Belief networks for q(S|X) under the cluster variation method
# ---------------------------------------------------------------------------


class BeliefNetworks(nn.Module):
    """Networks producing qN, qH, qV, qC under the CVM approximation.

    All beliefs share a BiLSTM feature backbone over the input sequence.
    Per-position concatenations of the relevant feature slices feed into
    small MLP heads that emit logits which are then normalised via softmax
    over the appropriate joint dimensions.
    """

    def __init__(
        self,
        feature_dim: int,
        K_list: List[int],
        hidden: int = 64,
    ):
        super().__init__()
        self.K_list = list(K_list)
        self.h = len(K_list) - 1
        self.feature_extractor = SequenceFeatureExtractor(feature_dim, hidden)
        F_dim = self.feature_extractor.out_dim

        # qN heads (per layer): (B, T, F) -> (B, T, K(i))
        self.qN_heads = nn.ModuleList([self._mlp(F_dim, hidden, K) for K in K_list])

        # qH head over root layer pairs (s_t^(0), s_{t-1}^(0)) for t=2..T
        # Input: concat of feats[t-1] and feats[t] -> (B, T-1, 2F)
        self.qH_head = self._mlp(2 * F_dim, hidden, K_list[0] * K_list[0])

        # qV heads (i=1..h): pair (s_1^(i), s_1^(i-1)). Input: feats[0] -> (B, F)
        self.qV_heads = nn.ModuleList(
            [self._mlp(F_dim, hidden, K_list[i] * K_list[i - 1]) for i in range(1, self.h + 1)]
        )

        # qC heads (i=1..h): triple (s_t^(i), s_{t-1}^(i), s_t^(i-1)) for t=2..T
        # Input: concat of feats[t-1], feats[t] -> (B, T-1, 2F)
        self.qC_heads = nn.ModuleList(
            [self._mlp(2 * F_dim, hidden, K_list[i] * K_list[i] * K_list[i - 1]) for i in range(1, self.h + 1)]
        )

    @staticmethod
    def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        feats = self.feature_extractor(x)  # (B, T, F)
        B, T, _ = feats.shape

        qN: List[torch.Tensor] = []
        for head, K in zip(self.qN_heads, self.K_list):
            logits = head(feats)  # (B, T, K)
            qN.append(F.softmax(logits, dim=-1))

        if T >= 2:
            pair_feats = torch.cat([feats[:, :-1], feats[:, 1:]], dim=-1)  # (B, T-1, 2F)
            qH_logits = self.qH_head(pair_feats)  # (B, T-1, K0*K0)
            K0 = self.K_list[0]
            qH = F.softmax(qH_logits, dim=-1).view(B, T - 1, K0, K0)

            qC: List[torch.Tensor] = []
            for idx, head in enumerate(self.qC_heads, start=1):
                K_i = self.K_list[idx]
                K_im1 = self.K_list[idx - 1]
                qc_logits = head(pair_feats)  # (B, T-1, K_i*K_i*K_im1)
                qc = F.softmax(qc_logits, dim=-1).view(B, T - 1, K_i, K_i, K_im1)
                qC.append(qc)
        else:
            K0 = self.K_list[0]
            qH = feats.new_zeros(B, 0, K0, K0)
            qC = []
            for idx in range(1, self.h + 1):
                K_i = self.K_list[idx]
                K_im1 = self.K_list[idx - 1]
                qC.append(feats.new_zeros(B, 0, K_i, K_i, K_im1))

        first_feats = feats[:, 0]  # (B, F)
        qV: List[torch.Tensor] = []
        for idx, head in enumerate(self.qV_heads, start=1):
            K_i = self.K_list[idx]
            K_im1 = self.K_list[idx - 1]
            qv_logits = head(first_feats)  # (B, K_i*K_im1)
            qV.append(F.softmax(qv_logits, dim=-1).view(B, K_i, K_im1))

        return {"qN": qN, "qH": qH, "qV": qV, "qC": qC}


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
        return F.log_softmax(self.B_logits[i - 1], dim=-1)

    def log_A(self, i: int) -> torch.Tensor:
        return F.log_softmax(self.A_logits[i - 1], dim=-1)

    def gaussian_params(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.mu[i], torch.clamp(self.log_sigma2[i], min=-8.0, max=8.0)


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
    qN: List[torch.Tensor]
    qH: torch.Tensor
    qV: List[torch.Tensor]
    qC: List[torch.Tensor]


class HGTR(nn.Module):
    """Hierarchical Granularity Transition Representation model."""

    def __init__(
        self,
        feature_dim: int,
        K_list: List[int],
        d0: int,
        enc_hidden: int = 64,
        belief_hidden: int = 64,
        dec_hidden: int = 64,
        data_type: str = "real",
    ):
        super().__init__()
        if len(K_list) < 1:
            raise ValueError("K_list must contain at least one entry (root layer)")
        self.K_list = list(K_list)
        self.h = len(K_list) - 1
        self.d0 = d0
        self.feature_dim = feature_dim
        self.data_type = data_type

        self.layer_dims = [d0] + [d0 * (2 ** (i - 1)) for i in range(1, self.h + 1)]
        self.d_total = sum(self.layer_dims)

        self.encoder = Encoder(feature_dim, self.layer_dims, hidden=enc_hidden)
        self.beliefs = BeliefNetworks(feature_dim, self.K_list, hidden=belief_hidden)
        self.decoder = Decoder(self.d_total, feature_dim, hidden=dec_hidden, data_type=data_type)
        self.gen = GenerativeParams(self.K_list, self.layer_dims)

    def reparam(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor, sample: bool = True) -> HGTROutput:
        mus, logvars = self.encoder(x)
        zs: List[torch.Tensor] = []
        for mu, logvar in zip(mus, logvars):
            z = self.reparam(mu, logvar) if sample else mu
            zs.append(z)
        z_concat = torch.cat(zs, dim=-1)  # (B, T, d_total)
        decoded = self.decoder(z_concat)

        beliefs = self.beliefs(x)
        return HGTROutput(
            mus=mus,
            logvars=logvars,
            z=zs,
            z_concat=z_concat,
            decoded=decoded,
            qN=beliefs["qN"],
            qH=beliefs["qH"],
            qV=beliefs["qV"],
            qC=beliefs["qC"],
        )


__all__ = [
    "Encoder",
    "Decoder",
    "BeliefNetworks",
    "GenerativeParams",
    "HGTR",
    "HGTROutput",
]
