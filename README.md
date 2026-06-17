# HGTR: Hierarchical Granularity Transition Representation

PDF論文 `HGTR___trial.pdf` で提案されている時系列データ向け階層的生成モデルと、その **SGVB-ELBO + Gumbel-Softmax** による推論フレームワークの PyTorch 実装です。

- 階層的離散潜在状態 `s_t^(i)` (層 `i = 0..h`、各層 `K(i)` クラスタ)
- 階層的連続潜在ベクトル `z_t^(i)` (`d(0)=d0`, `d(i)=d0*2^(i-1)` for i>=1)
- ニューラルデコーダ `f_θ(z_t)` で観測 `x_t` を生成（実数 / バイナリ両対応）
- 変分事後分布: `q(Z, S|X) = q(Z|X) q(S|Z)` で `q(s_t^(i)|·, z_t^(i))` は分析的な真の事後分布 (PDF 式(3))
- 離散状態のサンプリングは **Gumbel-Softmax 緩和** (PDF 式(12)) で微分可能化
  - 状態の組み合わせ爆発を回避し、CVM やメッセージパッシングを使わずに学習できる
- 損失は ELBO の負符号 `-L_ELBO`、PDF 式(10) のキャンセルにより 3 項のみ:

```
L_ELBO(X) = E_q[log p(X|Z)]                           ... reconstruction
          + H[q(Z|X)]                                  ... encoder Gaussian entropy
          + Σ_t Σ_i log Σ_{s'} p(s'|·) p(z_t^(i)|s')   ... per-(t,i) log marginal
```

## ディレクトリ構成

```
HGTR/
├── data/
│   └── __init__.py        # データの読み込み + 合成データ生成 + DataLoader
├── src/
│   ├── __init__.py
│   ├── utils.py           # Config / シード / デバイス / τ アニーリング / ckpt 保存・読込
│   ├── model.py           # Encoder, Decoder, GenerativeParams, HierarchicalGumbelSampler, HGTR
│   ├── loss.py            # 式(11) の ELBO 3 項と total_loss = -ELBO
│   ├── train.py           # Trainer (学習ループ + τ アニール + ログ + best/last 保存)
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

- `Config` (dataclass): `h`, `K_list`, `d0`, 各種隠れ次元、`lr`, `epochs`, `batch_size`, `tau_start`, `tau_end`, `tau_anneal_rate`, `data_type`, `feature_dim`, `seq_len`, `seed`, `device`, `out_dir` を保持
- `compute_tau(epoch, config)`: `tau(epoch) = max(tau_end, tau_start * exp(-rate*epoch))` で τ をアニーリング。`tau_anneal_rate` が `None` の場合は `epochs` から自動計算し、`epoch=epochs` でちょうど `tau_end` に到達
- `set_seed`, `get_device`, `ensure_dir`
- `save_checkpoint(path, model, config, extra)` / `load_checkpoint(path)`: モデル状態と設定をまとめて保存・復元

### `src/model.py`

| クラス | 役割 |
| --- | --- |
| `SequenceFeatureExtractor` | BiLSTM で `(B,T,D) -> (B,T,2H)` の特徴量 |
| `Encoder` | `g_φ`: 各層 `i` の `μ̃_t^(i)`, `log σ̃_t^(i)²` を出力 (PDF 式(4)) |
| `Decoder` | `f_θ`: 連結 `z_t -> (μ_x, log σ_x²)` (real) か Bernoulli logits (binary) |
| `GenerativeParams` | `B*`, `A*`, `B^(i)`, `A^(i)` を logits、`μ_k^(i)`, `log σ_k^(i)²` を `nn.Parameter` で保持 |
| `HierarchicalGumbelSampler` | 階層×時間の二重ループでソフトサンプル `ŝ_t^(i)` を生成し、`logsumexp(logits)` を log marginal として記録 |
| `HGTR` | 上記を統合し `forward(x) -> HGTROutput`、`set_tau(τ)` で温度を更新可能 |

`HGTROutput` の中身（テンソル形状）:
- `mus`, `logvars`: 長さ `h+1` のリスト、各要素 `(B, T, d(i))`
- `z`: 各層のリパラメータ化サンプル、`z_concat` は `(B, T, d_total)`
- `decoded`: real なら `{'mu', 'logvar'}`、binary なら `{'logits'}`
- `s_hat[i]`: `(B, T, K(i))`、Gumbel-Softmax のソフトサンプル `ŝ_t^(i)`
- `log_marginals[i]`: `(B, T)`、各 `(t, i)` の `logsumexp_{s'}(log p(s'|·) + log p(z|s'))`
- `q_logits[i]`: `(B, T, K(i))`、`log p(s|·) + log p(z|s)` の生 logits（`softmax` 取れば厳密事後 `q(s|·, z)`）

### `src/loss.py`

| 関数 | 役割 |
| --- | --- |
| `reconstruction_term(x, decoded, data_type)` | PDF 式(13)-(15) の `E_q[log p(X|Z)]` を 1-MC サンプルで計算（real/binary 両対応） |
| `entropy_qZ_term(logvars)` | PDF 式(11) の `+H[q(Z|X)] = T*d_total/2*(1+log 2π) + 1/2 Σ log σ̃²` |
| `log_marginal_term(log_marginals)` | PDF 式(11) 末尾の `Σ_t Σ_i log Σ_{s'} p(s'|·) p(z_t^(i)|s')` |
| `total_loss(x, out, data_type)` | `LossOutput`: `total = -ELBO`（最小化対象）、`elbo`, `rec`, `entropy_qZ`, `log_marg_sum` |

### `src/train.py`

- `Trainer`: Adam optimiser、勾配クリッピング、JSONL ログ (`outputs/train_log.jsonl`)、`best.pt`/`last.pt` 保存
- 各エポック開始時に `compute_tau(epoch-1, config)` を計算し `model.set_tau(τ)` で更新
- 監視値 (best 比較) は val があれば val、なければ train の `total`

### `src/infer.py`

- `run_inference(model, loader, device, out_dir, tau=None)`:
  - 推論時の τ は明示指定（既定では `tau_end` 相当）
  - 各サンプルについて以下を保存:
    - `outputs/infer.npz`:
      - `x`, `recon`, `z_mean_concat`
      - `s_hat_layer{i}`: `(N, T, K(i))` Gumbel-Softmax ソフトサンプル
      - `q_probs_layer{i}`: `(N, T, K(i))` 厳密な `q(s|·, z) = softmax(q_logits)`
      - `clusters_layer{i}`: `(N, T)` の `argmax q_probs_layer{i}`（整数コード）
    - `outputs/infer_summary.json`: メタ情報（`tau_used` を含む）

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
    --epochs 5 --batch-size 16 --n-sequences 64 --syn-seq-len 30 --syn-feature-dim 8 \
    --tau-start 1.0 --tau-end 0.5
```

学習ログは `outputs/train_log.jsonl`（各エポックの `total / elbo / rec / entropy_qZ / log_marg_sum / tau` を JSONL 出力）、推論結果は `outputs/infer.npz` と `outputs/infer_summary.json` に保存されます。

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
    --lr 1e-3 --epochs 30 --batch-size 32 \
    --tau-start 1.0 --tau-end 0.3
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
| `--enc-hidden` / `--dec-hidden` | Encoder / Decoder の隠れ次元 | 64 |
| `--lr` / `--epochs` / `--batch-size` / `--grad-clip` | 最適化設定 | 1e-3 / 20 / 16 / 5.0 |
| `--tau-start` | Gumbel-Softmax の初期温度 | 1.0 |
| `--tau-end` | Gumbel-Softmax の最終 (床) 温度 | 0.5 |
| `--tau-anneal-rate` | 指数減衰の率 (None なら自動) | None |
| `--data-type` | `real` (Gaussian) か `binary` (Bernoulli) | `real` |
| `--seed` / `--device` / `--out-dir` | 再現性・出力先 | 0 / `auto` / `outputs` |

## 数式と実装の対応

| 論文記号 / 式 | 実装 |
| --- | --- |
| 式(4) `q(z_t^(i)|X) = N(μ̃, σ̃²I)` | `Encoder` の `mu_heads[i]`, `logvar_heads[i]` |
| 式(3) `q(s|·, z) ∝ p(s|·) p(z|s)` | `HierarchicalGumbelSampler` 内の `logits = log p(s|·) + log p(z|s)` (`softmax` で厳密事後) |
| 式(11) の `p(s'|·)` 4 ケース | `_compute_log_prior` の if 分岐 |
| 　`t=1, i=0`: `B*` | `gen.log_B_root()` |
| 　`t=1, i>0`: `ŝ_t^(i-1)^T B^(i)` | `logsumexp(log ŝ_t^(i-1) + log B^(i))` |
| 　`t>1, i=0`: `ŝ_{t-1}^(0)^T A*` | `logsumexp(log ŝ_{t-1}^(0) + log A*)` |
| 　`t>1, i>0`: `ŝ_t^(i-1)^T A^(i) ŝ_{t-1}^(i)` | `logsumexp((log ŝ_parent + log ŝ_prev + log A^(i)).flatten)` |
| 式(12) Gumbel-Softmax | `F.gumbel_softmax(logits, tau, hard=False)` |
| 式(13)-(15) `E_q[log p(X|Z)]` | `loss.reconstruction_term` |
| 式(11) `+H[q(Z|X)]` | `loss.entropy_qZ_term` |
| 式(11) 末尾 `log Σ p(s'|·) p(z|s')` | `HierarchicalGumbelSampler` の `logsumexp(logits)` を `loss.log_marginal_term` で集計 |
| 損失 `-L_ELBO` | `loss.total_loss` の `total` フィールド |

## 出力ファイル

- `outputs/best.pt` / `outputs/last.pt`: モデル状態 + `Config` 辞書 (`load_checkpoint` で復元)
- `outputs/train_log.jsonl`: エポックごとの `epoch / split / tau / total / elbo / rec / entropy_qZ / log_marg_sum`
- `outputs/infer.npz`:
  - `x`: 入力 `(N, T, D)`
  - `recon`: 再構成（real なら `μ_x`、binary なら `sigmoid(logits)`）
  - `z_mean_concat`: `q(Z|X)` のリパラメータ化サンプルを連結したもの `(N, T, d_total)`
  - `s_hat_layer{i}`: `(N, T, K(i))` Gumbel-Softmax ソフトサンプル
  - `q_probs_layer{i}`: `(N, T, K(i))` 厳密な事後確率 `softmax(log p(s|·) + log p(z|s))`
  - `clusters_layer{i}`: `(N, T)` `argmax q_probs_layer{i}`（整数クラスタ ID）
- `outputs/infer_summary.json`: メタ情報（`tau_used` を含む）

## トラブルシューティング

- `--K` の長さが `h+1` でないと `ValueError`
- `--tau-start <= --tau-end` を指定すると τ は固定値 `tau_start` になります（アニールしない）
- 学習が発散する場合は `--lr` を `5e-4` 以下にする、`--tau-end` を `0.3-0.7` 程度に上げる、`--enc-hidden` などを小さくする等を試してください
- `data_type=binary` の場合は入力値が `[0,1]` であることを確認してください（`load_dataset` は値域を正規化しません）

## スコープ外（未実装）

- 分散学習・大規模データ向け最適化
- ハイパラ探索 (Optuna 等)
- ハード ST-Gumbel-Softmax (将来 `--gs-hard` フラグで追加可能)
- 高度な可視化（最低限の数値ログのみ）
