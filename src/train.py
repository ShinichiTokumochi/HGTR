"""Training loop for HGTR with Gumbel-Softmax sampling."""

from __future__ import annotations

import json
import math
import os
from typing import Optional

import torch
from torch.utils.data import DataLoader

from .loss import total_loss
from .model import HGTR
from .utils import Config, compute_tau, ensure_dir, save_checkpoint


def _move_to_device(batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(batch, (list, tuple)):
        batch = batch[0]
    return batch.to(device, non_blocking=True)


class Trainer:
    """Minimal trainer that maintains optimisation state and logs metrics."""

    def __init__(
        self,
        model: HGTR,
        config: Config,
        device: torch.device,
        out_dir: Optional[str] = None,
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.out_dir = out_dir or config.out_dir
        ensure_dir(self.out_dir)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        self.log_path = os.path.join(self.out_dir, "train_log.jsonl")
        self.best_path = os.path.join(self.out_dir, "best.pt")
        self.last_path = os.path.join(self.out_dir, "last.pt")
        self.best_loss = math.inf

    def _epoch(self, loader: DataLoader, train: bool, tau: float) -> dict:
        self.model.train(train)
        self.model.set_tau(tau)
        agg = {
            "total": 0.0,
            "elbo": 0.0,
            "rec": 0.0,
            "entropy_qZ": 0.0,
            "log_marg_sum": 0.0,
            "n": 0,
        }
        for batch in loader:
            x = _move_to_device(batch, self.device)
            if train:
                self.optimizer.zero_grad()
            out = self.model(x)
            loss = total_loss(x, out, data_type=self.model.data_type)
            if train:
                loss.total.backward()
                if self.config.grad_clip and self.config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.optimizer.step()

            bs = x.shape[0]
            agg["total"] += loss.total.item() * bs
            agg["elbo"] += loss.elbo.item() * bs
            agg["rec"] += loss.rec.item() * bs
            agg["entropy_qZ"] += loss.entropy_qZ.item() * bs
            agg["log_marg_sum"] += loss.log_marg_sum.item() * bs
            agg["n"] += bs
        return {k: (v / agg["n"] if k != "n" else v) for k, v in agg.items()}

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> dict:
        history = []
        for epoch in range(1, self.config.epochs + 1):
            tau = compute_tau(epoch - 1, self.config)
            train_metrics = self._epoch(train_loader, train=True, tau=tau)
            log_entry = {"epoch": epoch, "split": "train", "tau": tau, **train_metrics}
            history.append(log_entry)
            self._append_log(log_entry)

            if val_loader is not None:
                with torch.no_grad():
                    val_metrics = self._epoch(val_loader, train=False, tau=tau)
                val_entry = {"epoch": epoch, "split": "val", "tau": tau, **val_metrics}
                history.append(val_entry)
                self._append_log(val_entry)
                monitored = val_metrics["total"]
            else:
                monitored = train_metrics["total"]

            if monitored < self.best_loss:
                self.best_loss = monitored
                save_checkpoint(
                    self.best_path,
                    self.model,
                    self.config,
                    extra={"epoch": epoch, "loss": monitored, "tau": tau},
                )

            save_checkpoint(
                self.last_path,
                self.model,
                self.config,
                extra={"epoch": epoch, "loss": monitored, "tau": tau},
            )
            print(
                f"[epoch {epoch:>3}/{self.config.epochs}] tau={tau:.4f} "
                f"total={train_metrics['total']:.4f} elbo={train_metrics['elbo']:.4f} "
                f"rec={train_metrics['rec']:.4f} H[qZ]={train_metrics['entropy_qZ']:.4f} "
                f"log_marg={train_metrics['log_marg_sum']:.4f}"
            )
        return {"history": history, "best_loss": self.best_loss, "best_path": self.best_path}

    def _append_log(self, entry: dict) -> None:
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")


__all__ = ["Trainer"]
