# HGTR: Hierarchical Granularity Transition Representation

PDF論文 `HGTR___trial.pdf` で提案されている時系列データ向け階層的生成・推論フレームワークの PyTorch 実装です。

- 階層的離散潜在状態 `s_t^(i)` (層 `i = 0..h`、各層 `K(i)` クラスタ)
- 階層的連続潜在ベクトル `z_t^(i)` (`d(0)=d0`, `d(i)=d0*2^(i-1)` for i>=1)
- ニューラルデコーダ `f_θ(z_t)` で観測 `x_t` を生成（実数 / バイナリ両対応）
- 推論側は VFE (Variational Free Energy) を最小化
- 離散状態の事後分布 `q(S|X)` は CVM (Cluster Variation Method) により `q_C, q_H, q_V, q_N` で近似
- CVM の周辺整合性ペナルティ `L_CVM` を加えた合計損失 `L = ~L_VFE + λ L_CVM` を最小化

## ディレクトリ構成

```
HGTR/
├── data/
│   └── __init__.py        # データの読み込み + 合成データ生成 + DataLoader
├── src/
│   ├── __init__.py
│   ├── utils.py           # Config / シード / デバイス / ckpt 保存・読込
│   ├── model.py           # Encoder, Decoder, BeliefNetworks, GenerativeParams, HGTR
│   ├── loss.py            # ~L_VFE と L_CVM
│   ├── train.py           # Trainer (学習ループ + ログ + best/last 保存)
│   └── infer.py           # 学習済みモデルでの推論 + 結果の NPZ/JSON 保存
├── run.py                 # CLI エントリポイント (synthetic / train / infer)
├── requirements.txt
└── HGTR___trial.pdf       # 元論文
```

## 各ファイル/関数の役割

### `data/__init__.py`

| シンボル | 役割 |
| --- | --- |
| `DatasetBundle` | `(N, T, D)` の `data` テンソル、`data_type`、`feature_dim`、`seq_len` を束ねる dataclass |
| `load_dataset(path, fmt='auto', data_type, seq_len)` | `.csv` / `.npy` / `.npz` を読み込み `DatasetBundle` を返す。2-D 入力は単一系列とみなし、`seq_len` 指定時はチャンク分割 |
| `generate_synthetic_hierarchical(...)` | 論文の生成過程に従う合成時系列を作成（疎通テスト用） |
| `TimeSeriesDataset` / `make_dataloader` | PyTorch `Dataset` と `DataLoader` ヘルパ |

入力フォーマットの想定:
- `.npy`: shape `(T, D)` か `(N, T, D)` の `float`
- `.npz`: キー `data` に上記 array、任意で `data_type` (0-d 文字列)
- `.csv`: 1 行 = 1 時刻、列 = 特徴。`seq_len` 指定で時間方向にチャンク分割

### `src/utils.py`

- `Config` (dataclass): `h`, `K_list`, `d0`, 各種隠れ次元、`lr`, `epochs`, `batch_size`, `lambda_cvm`, `data_type`, `feature_dim`, `seq_len`, `seed`, `device`, `out_dir` を保持
- `set_seed`, `get_device`, `ensure_dir`
- `save_checkpoint(path, model, config, extra)` / `load_checkpoint(path)`: モデル状態と設定をまとめて保存・復元

### `src/model.py`

| クラス | 役割 |
| --- | --- |
| `SequenceFeatureExtractor` | BiLSTM で `(B,T,D) -> (B,T,2H)` の特徴量 |
| `Encoder` | `g_φ`: 各層 `i` の `μ̃_t^(i)`, `log σ̃_t^(i)²` を出力 (式(2)) |
| `Decoder` | `f_θ`: 連結 `z_t -> (μ_x, log σ_x²)` (real) か Bernoulli logits (binary) |
| `BeliefNetworks` | `g_N, g_H, g_V, g_C` を束ね `q_N`, `q_H`, `q_V`, `q_C` を出力 |
| `GenerativeParams` | `B*`, `A*`, `B^(i)`, `A^(i)`, `μ_k^(i)`, `log σ_k^(i)²` を学習可能パラメータとして保持 |
| `HGTR` | 上記を統合し `forward(x) -> HGTROutput` |

`HGTROutput` の中身（テンソル形状）:
- `mus`, `logvars`: 長さ `h+1` のリスト、各要素 `(B, T, d(i))`
- `z`: 各層のリパラメータ化サンプル、`z_concat` は `(B, T, d_total)`
- `decoded`: real なら `{'mu', 'logvar'}`、binary なら `{'logits'}`
- `qN[i]`: `(B, T, K(i))`
- `qH`: `(B, T-1, K(0), K(0))`、`dim=2` が `s_t^(0)`、`dim=3` が `s_{t-1}^(0)`
- `qV[i-1]`: `(B, K(i), K(i-1))`、`dim=1` が子層、`dim=2` が親層 (i=1..h)
- `qC[i-1]`: `(B, T-1, K(i), K(i), K(i-1))`、軸の意味は `(s_t^(i), s_{t-1}^(i), s_t^(i-1))`

### `src/loss.py`

| 関数 | 役割 |
| --- | --- |
| `compute_nu(T, h, device)` | 式(5) の `ν(t,i)` テンソル `(T, h+1)` を計算 |
| `reconstruction_term` | 式(9) `E_q[log p(X|Z)]` を 1-MC サンプルで計算（real/binary 両対応） |
| `log_p_z_given_s` | 式(10) `E_q[log p(Z|S)]` を `q_N[i]` で重み付け |
| `log_p_s` | 式(12) `E_q[log p(S)]`：`B*`/`B^(i)`/`A*`/`A^(i)` を `q_N`/`q_V`/`q_H`/`q_C` で重み付けして einsum |
| `neg_entropy_qZ` | 式(13) `E_q[log q(Z|X)]`（標準ガウシアン微分エントロピー） |
| `neg_entropy_qS` | 式(14) `E_q[log q(S|X)]`（CVM ベリーフのエントロピー＋ν重み付き qN 項） |
| `vfe_loss` | 上記を組み合わせ `~L_VFE = -rec - log_pzs - log_ps + elogq_z + elogq_s` |
| `cvm_consistency_loss` | `q_H, q_V, q_C` を周辺化した分布と `q_N` の二乗誤差ペナルティ |
| `total_loss` | `L = ~L_VFE + λ * L_CVM` |

サイン規約: 返り値はすべて **最小化対象**。`vfe` を最小化する形に揃えています。

### `src/train.py`

- `Trainer`: Adam optimiser、勾配クリッピング、`outputs/train_log.jsonl` への JSONL ログ、`best.pt` / `last.pt` 保存
- `fit(train_loader, val_loader=None)` で学習、ベストモデルの監視値は val があれば val、なければ train

### `src/infer.py`

- `run_inference(model, loader, device, out_dir)`:
  - `q(Z|X)` の平均ベクトル（連結）と各層 `q_N` 系列を保存
  - 各層について `argmax q_N(s_t^(i))` を `clusters_layer{i}` として保存
  - `outputs/infer.npz`（`x`, `recon`, `z_mean_concat`, `qN_layer{i}`, `clusters_layer{i}`）と `infer_summary.json`

### `run.py`

`argparse` ベースの CLI。3 モード:
- `--mode synthetic`: 合成データを生成して学習＋推論
- `--mode train`: `--data-path` のデータで学習＋推論
- `--mode infer`: `--ckpt` の学習済みモデルで推論のみ

## インストール

```bash
pip install -r requirements.txt
```

## 実行例

### 合成データで疎通確認 (smoke test)

```bash
python run.py --mode synthetic --h 2 --K 8 4 2 --d0 4 \
    --epochs 5 --batch-size 16 --n-sequences 64 --syn-seq-len 30 --syn-feature-dim 8
```

学習ログは `outputs/train_log.jsonl`、推論結果は `outputs/infer.npz` と `outputs/infer_summary.json` に保存されます。

合成データを保存しておきたい場合:

```bash
python run.py --mode synthetic --save-data data/synthetic.npz \
    --h 1 --K 4 2 --d0 2 --epochs 3 --n-sequences 32 --syn-seq-len 20 --syn-feature-dim 4
```

### 自前データで学習

```bash
python run.py --mode train \
    --data-path data/sample.csv --data-type real --seq-len 50 \
    --h 1 --K 6 3 --d0 4 \
    --lr 1e-3 --epochs 30 --batch-size 32 --lambda-cvm 1.0
```

### 学習済みモデルで推論

```bash
python run.py --mode infer \
    --ckpt outputs/best.pt --data-path data/sample.csv --data-type real
```

## ハイパーパラメータ概観

| 引数 | 意味 | 既定値 |
| --- | --- | --- |
| `--h` | 階層深さ。層は 0..h | 2 |
| `--K` | 各層クラスタ数。長さは `h+1` | `8 4 2` |
| `--d0` | 層 0 の潜在次元（層 i は `d0 * 2^(i-1)`、i=0 は `d0`） | 4 |
| `--enc-hidden` / `--belief-hidden` / `--dec-hidden` | 各 NN の隠れ次元 | 64 |
| `--lr` / `--epochs` / `--batch-size` / `--grad-clip` | 最適化設定 | 1e-3 / 20 / 16 / 5.0 |
| `--lambda-cvm` | CVM 整合性ペナルティの重み λ | 1.0 |
| `--data-type` | `real` (Gaussian) か `binary` (Bernoulli) | `real` |
| `--seed` / `--device` / `--out-dir` | 再現性・出力先 | 0 / `auto` / `outputs` |

## 数式と実装の対応

| 論文記号 | 実装 |
| --- | --- |
| `B*`, `A*` | `GenerativeParams.B_root_logits`, `A_root_logits` (`log_softmax` で正規化) |
| `B^(i)` | `GenerativeParams.B_logits[i-1]` (`(K(i-1), K(i))`) |
| `A^(i)` | `GenerativeParams.A_logits[i-1]` (`(K(i-1), K(i), K(i))`、最後の軸が現状態) |
| `μ_k^(i), log σ_k^(i)²` | `GenerativeParams.mu[i]`, `log_sigma2[i]` |
| `μ̃_t^(i), log σ̃_t^(i)²` | `Encoder` の `mu_heads[i]`, `logvar_heads[i]` 出力 |
| `q_N(s_t^(i))` | `BeliefNetworks.qN_heads[i]` の softmax (`(B,T,K(i))`) |
| `q_H(s_t^(0), s_{t-1}^(0))` | `BeliefNetworks.qH_head` (`(B,T-1,K0,K0)`) |
| `q_V(s_1^(i), s_1^(i-1))` | `BeliefNetworks.qV_heads[i-1]` (`(B,K(i),K(i-1))`) |
| `q_C(s_t^(i), s_{t-1}^(i), s_t^(i-1))` | `BeliefNetworks.qC_heads[i-1]` (`(B,T-1,K(i),K(i),K(i-1))`) |
| 式(6) `~L_VFE` | `loss.vfe_loss` |
| `L_CVM` | `loss.cvm_consistency_loss` |
| `L = ~L_VFE + λ L_CVM` | `loss.total_loss` |

## 出力ファイル

- `outputs/best.pt` / `outputs/last.pt`: モデル状態 + `Config` 辞書 (`load_checkpoint` で復元)
- `outputs/train_log.jsonl`: エポックごとの `total / vfe / cvm / rec` 平均
- `outputs/infer.npz`:
  - `x`: 入力 `(N, T, D)`
  - `recon`: 再構成（real なら `μ_x`、binary なら `sigmoid(logits)`)
  - `z_mean_concat`: `q(Z|X)` の平均ベクトルを連結したもの `(N, T, d_total)`
  - `qN_layer{i}`: `(N, T, K(i))` の posterior probabilities
  - `clusters_layer{i}`: `(N, T)` の最尤クラスタ ID
- `outputs/infer_summary.json`: メタ情報

## トラブルシューティング

- `--K` の長さが `h+1` でないと `ValueError`。
- `T` が 1 の場合 `q_H` / `q_C` 系の項は全て無効化されます（境界条件）。
- 学習が発散する場合は `--lambda-cvm` を 0.1〜0.5 に下げる、`--lr` を `5e-4` 以下にする、`--enc-hidden` などを小さくする等を試してください。
- `data_type=binary` の場合は入力値が `[0,1]` であることを確認してください（`load_dataset` は値域を正規化しません）。

## スコープ外（未実装）

- 分散学習・大規模データ向け最適化
- ハイパラ探索 (Optuna 等)
- 高度な可視化（最低限の数値ログのみ）
