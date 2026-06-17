"""Command-line entry point for the HGTR framework.

Modes:
    --mode synthetic : generate synthetic data, train, then run inference
    --mode train     : train on a CSV/NPY/NPZ dataset (uses ``data.load_dataset``)
    --mode infer     : run inference using a saved checkpoint

Examples:
    python run.py --mode synthetic --h 2 --K 8 4 2 --d0 4 --epochs 5
    python run.py --mode train --data-path data/sample.csv --data-type real \
        --h 1 --K 6 3 --d0 4 --epochs 30
    python run.py --mode infer --ckpt outputs/best.pt --data-path data/sample.csv
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from data import (
    DatasetBundle,
    generate_synthetic_hierarchical,
    load_dataset,
    make_dataloader,
)
from src.infer import run_inference
from src.model import HGTR
from src.train import Trainer
from src.utils import Config, ensure_dir, get_device, load_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HGTR training/inference entry point")
    p.add_argument("--mode", choices=["synthetic", "train", "infer"], required=True)

    p.add_argument("--data-path", type=str, default=None, help="Path to CSV/NPY/NPZ dataset")
    p.add_argument("--data-type", choices=["real", "binary"], default="real")
    p.add_argument("--seq-len", type=int, default=None, help="Chunk length when loading 2-D data")

    p.add_argument("--h", type=int, default=2, help="Max hierarchy depth (layers indexed 0..h)")
    p.add_argument("--K", type=int, nargs="+", default=[4, 4, 4], help="Cluster counts per layer")
    p.add_argument("--d0", type=int, default=4, help="Latent dimension at layer 0")

    p.add_argument("--enc-hidden", type=int, default=64)
    p.add_argument("--dec-hidden", type=int, default=64)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-clip", type=float, default=5.0)

    p.add_argument("--tau-start", type=float, default=0.5,
                   help="Initial Gumbel-Softmax temperature")
    p.add_argument("--tau-end", type=float, default=0.001,
                   help="Final (floor) Gumbel-Softmax temperature")
    p.add_argument("--tau-anneal-rate", type=float, default=None,
                   help="Exponential decay rate for tau. If unset, computed from epochs")

    p.add_argument("--n-sequences", type=int, default=128, help="Synthetic mode only")
    p.add_argument("--syn-seq-len", type=int, default=30, help="Synthetic mode only")
    p.add_argument("--syn-feature-dim", type=int, default=8, help="Synthetic mode only")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out-dir", type=str, default="outputs")
    p.add_argument("--ckpt", type=str, default=None, help="Checkpoint path for infer mode")
    p.add_argument("--save-data", type=str, default=None,
                   help="Synthetic mode: save generated data to this NPZ path")
    return p.parse_args()


def build_config(args: argparse.Namespace, feature_dim: int, seq_len: int) -> Config:
    if len(args.K) != args.h + 1:
        raise ValueError(f"--K must have h+1={args.h + 1} entries, got {len(args.K)}")
    return Config(
        h=args.h,
        K_list=list(args.K),
        d0=args.d0,
        enc_hidden=args.enc_hidden,
        dec_hidden=args.dec_hidden,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_clip=args.grad_clip,
        tau_start=args.tau_start,
        tau_end=args.tau_end,
        tau_anneal_rate=args.tau_anneal_rate,
        data_type=args.data_type,
        feature_dim=feature_dim,
        seq_len=seq_len,
        seed=args.seed,
        device=args.device,
        out_dir=args.out_dir,
    )


def build_model(config: Config) -> HGTR:
    return HGTR(
        feature_dim=config.feature_dim,
        K_list=config.K_list,
        d0=config.d0,
        enc_hidden=config.enc_hidden,
        dec_hidden=config.dec_hidden,
        data_type=config.data_type,
        tau=config.tau_start,
    )


def get_bundle(args: argparse.Namespace) -> DatasetBundle:
    if args.mode == "synthetic":
        return generate_synthetic_hierarchical(
            n_sequences=args.n_sequences,
            seq_len=args.syn_seq_len,
            feature_dim=args.syn_feature_dim,
            h=args.h,
            K_list=list(args.K),
            d0=args.d0,
            data_type=args.data_type,
            seed=args.seed,
        )
    if args.data_path is None:
        raise ValueError("--data-path is required for train/infer modes")
    return load_dataset(args.data_path, data_type=args.data_type, seq_len=args.seq_len)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    ensure_dir(args.out_dir)

    if args.mode == "infer":
        if not args.ckpt:
            raise ValueError("--ckpt is required for --mode infer")
        ckpt = load_checkpoint(args.ckpt, map_location=str(device))
        cfg_dict = ckpt["config"]
        config = Config(**cfg_dict)
        config.out_dir = args.out_dir
        bundle = get_bundle(args)
        if bundle.feature_dim != config.feature_dim:
            raise ValueError(
                f"Dataset feature_dim ({bundle.feature_dim}) does not match "
                f"checkpoint feature_dim ({config.feature_dim})"
            )
        model = build_model(config)
        model.load_state_dict(ckpt["model_state"])
        loader = make_dataloader(bundle, batch_size=args.batch_size, shuffle=False)
        result = run_inference(model, loader, device, out_dir=args.out_dir, tau=config.tau_end)
        print(json.dumps(result["summary_obj"], indent=2))
        return

    bundle = get_bundle(args)
    config = build_config(args, feature_dim=bundle.feature_dim, seq_len=bundle.seq_len)
    config.data_type = bundle.data_type
    print(f"Loaded dataset: shape={tuple(bundle.data.shape)} type={bundle.data_type}")

    if args.mode == "synthetic" and args.save_data:
        ensure_dir(os.path.dirname(args.save_data) or ".")
        import numpy as np
        np.savez_compressed(
            args.save_data,
            data=bundle.data.numpy(),
            data_type=np.array(bundle.data_type),
        )
        print(f"Saved synthetic dataset to {args.save_data}")

    model = build_model(config)
    print(
        f"Model: layer_dims={model.layer_dims} d_total={model.d_total} "
        f"K_list={model.K_list} tau_start={config.tau_start} tau_end={config.tau_end}"
    )

    loader = make_dataloader(bundle, batch_size=config.batch_size, shuffle=True)
    trainer = Trainer(model, config, device=device, out_dir=args.out_dir)
    history = trainer.fit(loader)
    print(f"Training finished. best_loss={history['best_loss']:.4f} ckpt={history['best_path']}")

    eval_loader = make_dataloader(bundle, batch_size=config.batch_size, shuffle=False)
    result = run_inference(model, eval_loader, device, out_dir=args.out_dir, tau=config.tau_end)
    print(json.dumps(result["summary_obj"], indent=2))


if __name__ == "__main__":
    main()
