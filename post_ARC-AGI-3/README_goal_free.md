# Goal-free DINO-WM for ARC-AGI-3

## 概要
`20260203_ARC_AGI_3_goal_free_dino_wm.ipynb` は、DINOv2特徴空間の世界モデル + MPC を **ゴール画像なし探索（Goal-free探索）** として動かす最小構成のノートです。

探索目的A（MPCスコア）:
- Change: `||z_{t+1} - z_t||`
- Novelty: 過去特徴からの距離
- Uncertainty: アンサンブル世界モデルの予測分散
- DeadPenalty: 変化が小さい/ループに軽い罰

## 必須要件
- **GPU必須（CUDA）**
  - `torch.cuda.is_available() == True` でない場合は `RuntimeError` で停止します（CPUフォールバックなし）。
- **dino_wm のclone済み**
  - リポジトリ直下に `./dino_wm` がある前提。
- **DINOv2（dino_wm準拠）**
  - 既定は `torch.hub.load("facebookresearch/dinov2", ...)` を使用（dino_wmと同じ指定）。
  - ノート内で自動的に重み取得を試みます（ネットワーク必須）。
  - オフライン運用時は `DINO_REPO_PATH`（ローカルrepo）と `DINO_WEIGHTS_PATH`（`.pth`重み）を指定。
- **ARC-AGI-3 APIキー**
  - `ARC_API_KEY` を環境変数かノート内セルで設定。

## 実行手順
1. 事前準備（例）
   - `export ARC_API_KEY=...`
   - （オフライン時のみ）`export DINO_REPO_PATH=/path/to/dinov2`
   - （オフライン時のみ）`export DINO_WEIGHTS_PATH=/path/to/dinov2_vits14.pth`
2. ノートブック実行
   - `post_ARC-AGI-3/20260203_ARC_AGI_3_goal_free_dino_wm.ipynb`
   - 上から順に実行してください。
3. ログ確認
   - 各ステップで `action_type / click_index / Change / Novelty / Uncertainty / DeadPenalty / J / topk_mean` が出力されます。

## 想定obs形式
- `obs.frame[-1]` が `(64, 64)` の色IDグリッド（0..15）
- `obs.available_actions` は `[1..6]`（ACTION1-5 + ACTION6=CLICK）

## クリック候補
- `K` 個の候補点を離散化して使用。
- 初期はグリッド候補、任意でフレーム差分ベース候補を混ぜます。

## 不備・仮定・未対応
- オフライン時は **DINOv2重みとローカルrepoの事前配置が必須** です。
- ネットワーク利用可能な場合はノート内で `torch.hub` により自動取得します（dino_wmと同じ挙動）。
- 世界モデルはオンライン学習の最小実装で、性能は限定的です。
- ACTION1-5 の具体的な意味（UP/DOWN/LEFT/RIGHT/SPACE 等）は環境依存のため、必要に応じてマッピングを調整してください。
- ARC-AGI-3環境に接続できない場合は、ノート内の `DummyEnv` を使って MPC再計画ログのみ確認できます。実環境用のAdapterはユーザー環境に合わせて差し替えが必要です。

## 動作確認の目安
- 数十ステップのループで `MPC → 1手実行 → 再計画` がログで確認できること。
- `J` に Novelty / Uncertainty が実際に加算されている数値が出ること。
