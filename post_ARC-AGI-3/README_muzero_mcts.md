# ARC-AGI-3 MuZero + MCTS (PyTorch)

## 概要
- `michaelnny/muzero` を参考にした最小構成の MuZero + MCTS 実装
- ARC-AGI-3 の6行動（UP/DOWN/LEFT/RIGHT/SPACE/CLICK）に対応
- CLICKは連続座標ではなく、候補点K個（デフォルト64）へ離散化
- GPU(CUDA)必須。CPUフォールバックは禁止

## 実行手順
1. `ARC_API_KEY` を設定
2. `post_ARC-AGI-3/20260203_ARC_AGI_3_muzero_mcts.ipynb` を上から順に実行
3. 末尾の短い実行セルで 1〜3 エピソードの self-play + 学習 + ログを確認

## 依存
- `arc-agi`
- `torch` (CUDA版)
- `numpy`
- `opencv-python`
- `matplotlib`

## 主要ハイパラ（ノートブック内で変更）
- `K=64`: click候補数（分岐制御）
- `NUM_SIMULATIONS=200`: MCTS探索回数
- `DISCOUNT=0.997`
- `N_STEP=5`: n-step return
- `BATCH_SIZE=32`
- `LR=1e-4`
- `CLICK_CANDIDATE_MODE`: `"grid"` or `"diff"`

## クリック候補（必須要件）
- `generate_click_candidates(obs, prev_obs, K, mode)` を使用
- `grid`: 64x64上の均等配置
- `diff`: 前フレームとの差分領域の重心 + 現フレーム連結成分重心 + grid補完
- MCTS中はrootで固定（各ステップで更新）

## 重み保存/読込
- `save_checkpoint(path, model, optimizer, step)`
- `load_checkpoint(path, model, optimizer)`

## 既知の仮定・未対応
- `GameAction.ACTION1..5` が `UP/DOWN/LEFT/RIGHT/SPACE` に対応する前提
- 環境から直接報酬が取れない場合、簡易なヒューリスティック報酬を使用
- value/rewardの学習は最小構成（unrollの簡略化、reanalysisなし）
- MCTSの有効行動マスクはrootの`available_actions`に依存（内部ノードは同一マスク）
- クリック候補は単純ヒューリスティック（grid/diff）で、学習で最適化されない
- 長期学習の安定性は未検証（短い self-play 向け）

## 参考
- `michaelnny/muzero` の設計（Representation/Dynamics/Prediction, MCTS, ReplayBuffer）を最小差分で踏襲
