# -*- coding: utf-8 -*-
"""
データセット読み込みとDataLoaderの作成
"""

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_from_disk
import numpy as np


class FramePredictionDataset(Dataset):
    """
    フレーム予測用のデータセット

    Input: 現在のframe (1, 64, 64) + current_action
    Output: 次のframe (1, 64, 64)

    game_idが異なるペアは除外される
    """

    def __init__(self, hf_dataset, num_actions=9, pre_filtered=False):
        """
        Args:
            hf_dataset: Hugging Face Datasetオブジェクト
            num_actions: アクションの総数（デフォルト9）
            pre_filtered: 既に有効ペアでフィルタリング済みかどうか
        """
        self.data = hf_dataset
        self.num_actions = num_actions
        self.pre_filtered = pre_filtered

        if pre_filtered:
            # 既にフィルタリング済みだが、念のためstepの連続性を確認
            # データは [k, k+1, m, m+1, ...] という形式で、2個ずつがペア
            self.valid_indices = []
            for idx in range(0, len(self.data) - 1, 2):
                current = self.data[idx]
                next_data = self.data[idx + 1]
                # game_idが同じ かつ stepが連続している場合のみ有効
                if (current['game_id'] == next_data['game_id'] and
                    next_data['step'] == current['step'] + 1):
                    self.valid_indices.append(idx)
            print(f'事前フィルタリング済み（検証後）: {len(self.valid_indices)} ペア')
        else:
            # 有効なインデックスのリストを作成
            # game_idが同じ かつ stepが連続しているペアのみ
            self.valid_indices = []
            for idx in range(len(self.data) - 1):
                current = self.data[idx]
                next_data = self.data[idx + 1]

                current_game_id = current['game_id']
                next_game_id = next_data['game_id']
                current_step = current['step']
                next_step = next_data['step']

                # game_idが同じ かつ stepが連続している場合のみ有効
                if current_game_id == next_game_id and next_step == current_step + 1:
                    self.valid_indices.append(idx)

            print(f'有効なペア数: {len(self.valid_indices)} / {len(self.data) - 1} (除外: {len(self.data) - 1 - len(self.valid_indices)})')

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        # 有効なインデックスを取得
        real_idx = self.valid_indices[idx]

        # 現在のフレームとアクション
        current = self.data[real_idx]
        # 次のフレーム（ターゲット）
        next_frame = self.data[real_idx + 1]

        # フレームをテンソルに変換
        # frameは (n, 64, 64) の形状で、nは可変
        # 最後の64x64のみを使用 -> (4096,) に flatten
        current_frame_np = np.array(current['frame'])
        target_frame_np = np.array(next_frame['frame'])

        # 最後のフレームを使用
        current_frame = torch.tensor(current_frame_np[-1], dtype=torch.long).flatten()
        target_frame = torch.tensor(target_frame_np[-1], dtype=torch.long).flatten()

        # アクションID
        action = current['current_action']

        return {
            'frame': current_frame,
            'action': action,
            'target': target_frame
        }


def create_dataloader(dataset_path, split_name, batch_size=32, shuffle=True, num_workers=4, train_size=None, val_size=None, random_split=True, seed=42):
    """
    DataLoaderを作成

    Args:
        dataset_path: データセットのパス
        split_name: 使用するsplit名 (例: 'as66-0')
        batch_size: バッチサイズ
        shuffle: シャッフルするかどうか
        num_workers: ワーカー数
        train_size: 訓練データのサイズ（Noneの場合は全て使用）
        val_size: 検証データのサイズ（Noneの場合は全て使用）
        random_split: ランダムに分割するかどうか（デフォルトTrue）
        seed: ランダムシード（random_split=Trueの場合に使用）

    Returns:
        (train_loader, val_loader)
    """
    # データセットを読み込み
    dataset_dict = load_from_disk(dataset_path)
    hf_dataset = dataset_dict[split_name]

    total_len = len(hf_dataset)

    # train_sizeとval_sizeに基づいて分割
    if train_size is None and val_size is None:
        # 両方Noneの場合はエラー
        raise ValueError("train_size と val_size の少なくとも一方を指定してください")

    # まず有効なペアのインデックスを抽出（game_id同じ & step連続）
    # 高速化のため、一度に全データのgame_idとstepを取得
    game_ids = hf_dataset['game_id']
    steps = hf_dataset['step']

    valid_pair_indices = []
    for idx in range(total_len - 1):
        if (game_ids[idx] == game_ids[idx + 1] and
            steps[idx + 1] == steps[idx] + 1):
            valid_pair_indices.append(idx)

    print(f'有効なペア総数: {len(valid_pair_indices)} / {total_len - 1}')

    # 有効なペアの数に基づいてtrain_size/val_sizeを調整
    total_valid = len(valid_pair_indices)

    # train_sizeの決定
    if train_size is None:
        train_size = total_valid - val_size if val_size is not None else total_valid
    train_size = min(train_size, total_valid)

    # val_sizeの決定
    if val_size is None:
        val_size = total_valid - train_size
    val_size = min(val_size, total_valid - train_size)

    # データが足りない場合は調整
    if train_size + val_size > total_valid:
        print(f'警告: train_size({train_size}) + val_size({val_size}) が有効ペア数({total_valid})を超えています')
        print(f'val_sizeを {total_valid - train_size} に調整します')
        val_size = total_valid - train_size

    # train/valに分割
    if random_split:
        # 有効なペアをランダムに分割
        np.random.seed(seed)
        shuffled_indices = np.random.permutation(len(valid_pair_indices))

        # train_size個のペアを選択
        train_selected = shuffled_indices[:train_size]
        # val_size個のペアを選択
        val_selected = shuffled_indices[train_size:train_size + val_size]

        # 選択したペアのインデックスを取得
        train_pair_start_indices = [valid_pair_indices[i] for i in train_selected]
        val_pair_start_indices = [valid_pair_indices[i] for i in val_selected]

        # ペアの開始位置から、(k, k+1)の両方を含むインデックスリストを作成
        train_indices = []
        for k in train_pair_start_indices:
            train_indices.extend([k, k + 1])

        val_indices = []
        for k in val_pair_start_indices:
            val_indices.extend([k, k + 1])

        # 選択したインデックスでデータセットを作成
        train_dataset = FramePredictionDataset(hf_dataset.select(train_indices), pre_filtered=True)
        val_dataset = FramePredictionDataset(hf_dataset.select(val_indices), pre_filtered=True)
    else:
        # 順序通りに分割
        train_pair_indices = valid_pair_indices[:train_size]
        val_pair_indices = valid_pair_indices[train_size:train_size + val_size]

        train_dataset = FramePredictionDataset(hf_dataset.select(train_pair_indices), pre_filtered=False)
        val_dataset = FramePredictionDataset(hf_dataset.select(val_pair_indices), pre_filtered=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader
