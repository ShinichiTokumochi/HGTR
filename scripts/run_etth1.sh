#!/usr/bin/env bash
# Preprocess ETTh1.csv and train HGTR via run.py.
#
# Usage (from repository root):
#   bash scripts/run_etth1.sh
#   EPOCHS=5 bash scripts/run_etth1.sh
#   bash scripts/run_etth1.sh --device cuda
#   bash scripts/run_etth1.sh --infer-only

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CSV_PATH="${CSV_PATH:-data/ETTh1.csv}"
NPY_PATH="${NPY_PATH:-data/ETTh1_features.npy}"
META_PATH="${META_PATH:-data/ETTh1_preprocess.json}"
OUT_DIR="${OUT_DIR:-outputs/ETTh1}"
SEQ_LEN="${SEQ_LEN:-1024}"
EPOCHS="${EPOCHS:-500}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-auto}"
BATCH_SIZE="${BATCH_SIZE:-16}"

MODE="train"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --infer-only)
      MODE="infer"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

echo "==> Preprocessing ${CSV_PATH}"
uv run python - "$CSV_PATH" "$NPY_PATH" "$META_PATH" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

csv_path, npy_path, meta_path = sys.argv[1:4]
feature_cols = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]

df = pd.read_csv(csv_path)
missing = [c for c in feature_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in {csv_path}: {missing}")

values = df[feature_cols].to_numpy(dtype=np.float32)
mean = values.mean(axis=0)
std = values.std(axis=0)
std = np.where(std < 1e-8, 1.0, std)
normalized = (values - mean) / std

npy = Path(npy_path)
npy.parent.mkdir(parents=True, exist_ok=True)
np.save(npy, normalized.astype(np.float32))

meta = {
    "source_csv": csv_path,
    "feature_cols": feature_cols,
    "n_timesteps": int(normalized.shape[0]),
    "feature_dim": int(normalized.shape[1]),
    "mean": mean.tolist(),
    "std": std.tolist(),
}
Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"Saved preprocessed data: {npy_path} shape={normalized.shape}")
print(f"Saved metadata: {meta_path}")
PY

COMMON_ARGS=(
  --data-path "$NPY_PATH"
  --data-type real
  --seq-len "$SEQ_LEN"
  --batch-size "$BATCH_SIZE"
  --seed "$SEED"
  --device "$DEVICE"
  --out-dir "$OUT_DIR"
)

if [[ "$MODE" == "infer" ]]; then
  CKPT="${CKPT:-$OUT_DIR/best.pt}"
  echo "==> Running inference with ${CKPT}"
  uv run python run.py --mode infer \
    --ckpt "$CKPT" \
    "${COMMON_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
else
  echo "==> Training HGTR on ETTh1"
  uv run python run.py --mode train \
    --h 1 --K 4 4 --d0 1 \
    --epochs "$EPOCHS" \
    "${COMMON_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
fi
