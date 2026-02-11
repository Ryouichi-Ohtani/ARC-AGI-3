# -*- coding: utf-8 -*-
"""
data/20260107random_frames/*.jsonl
を読み込む

以下のデータ形式に変換する（各ステップを個別の行として展開）

カラム:
- frame: array of int (現在のフレーム)
- game: str (ゲーム名、game_idから"-"でsplitした最初の要素)
- game_id: str (元のgame_id)
- current_action: int (現在のアクション)
- step: int (時系列内のステップ番号)
- level: int (スコア/レベル)

全てのデータを結合して1つのdatasetにする

debug用に、処理するファイル数を制限するオプションをつける

"""

import json
import glob
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
from datasets import Dataset, DatasetDict


def load_jsonl_file(filepath):
    """JSONLファイルを読み込み、各ステップを個別の行として展開したデータを返す"""

    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [json.loads(line) for line in f]

    # 有効なデータのみ抽出
    valid_data = []
    for line in lines:
        data = line['data']
        if 'frame' in data and 'action_input' in data and 'game_id' in data:
            valid_data.append(data)

    if len(valid_data) == 0:
        return []

    # game_idを"-"で分割して最初の要素を取得
    game = valid_data[0]['game_id'].split('-')[0]
    game_id = valid_data[0]['game_id']

    # このファイルに複数のレベルが含まれているかチェック
    unique_scores = set(d['score'] for d in valid_data)
    has_level_up = len(unique_scores) > 1
    max_level = max(unique_scores) if has_level_up else -1

    # 各ステップを個別の行として展開
    rows = []
    for step, d in enumerate(valid_data):
        row = {
            'frame': d['frame'],
            'game': game,
            'game_id': game_id,
            'current_action': d['action_input']['id'],
            'step': step,
            'level': d['score'],
            'has_level_up': has_level_up,
            'max_level': max_level
        }
        rows.append(row)

    return rows


def main():
    parser = argparse.ArgumentParser(description='JSONLファイルをデータセットに変換')
    parser.add_argument('--max_files', type=int, default=None,
                        help='処理するファイルの最大数 (debug用)')
    parser.add_argument('--input_dir', type=str,
                        default='data/20260107random_frames',
                        help='入力ディレクトリ')
    parser.add_argument('--output', type=str,
                        default='dataset',
                        help='出力ディレクトリ名')
    parser.add_argument('--upload', action='store_true',
                        help='Hugging Face Hubにアップロードする')
    parser.add_argument('--repo_id', type=str,
                        default='third-intelligence-research/20260107-ARCAGI3-RandomFrames',
                        help='アップロード先のHugging Face Hub repo ID')
    parser.add_argument('--max_rows_per_split', type=int, default=6000,
                        help='各splitあたりの最大行数')

    args = parser.parse_args()

    # JSONLファイルのリストを取得
    jsonl_files = glob.glob(f'{args.input_dir}/*.jsonl')

    if args.max_files is not None:
        jsonl_files = jsonl_files[:args.max_files]
        print(f'処理するファイル数を {args.max_files} に制限します')

    print(f'合計 {len(jsonl_files)} ファイルを処理します')

    # game名とレベルごとにデータを収集
    game_level_data = {}

    for filepath in tqdm(jsonl_files, desc='ファイルを処理中'):
        try:
            rows = load_jsonl_file(filepath)
            for row in rows:
                game_name = row['game']
                level = row['level']
                split_name = f'{game_name}-{level}'

                if split_name not in game_level_data:
                    game_level_data[split_name] = []
                game_level_data[split_name].append(row)
        except Exception as e:
            print(f'エラー: {filepath} - {e}')
            continue

    total_rows = sum(len(rows) for rows in game_level_data.values())
    print(f'合計 {total_rows} 行のデータを作成しました')
    print(f'splits数: {len(game_level_data)}')

    # Hugging Face Dataset形式に変換
    dataset_dict = {}
    max_rows_per_split = args.max_rows_per_split

    for split_name, rows in sorted(game_level_data.items()):
        print(f'\n{split_name}: {len(rows)} 行を変換中...')

        # レベルアップしているjsonl由来の行を優先
        # game_idごとにグループ化し、has_level_up=Trueのものを優先
        game_id_groups = {}
        for row in rows:
            gid = row['game_id']
            if gid not in game_id_groups:
                game_id_groups[gid] = []
            game_id_groups[gid].append(row)

        # 優先度をつけてソート
        prioritized_games = []
        non_prioritized_games = []

        for gid, group_rows in game_id_groups.items():
            has_level_up = group_rows[0].get('has_level_up', False)
            max_level = group_rows[0].get('max_level', -1)

            if has_level_up:
                prioritized_games.append((max_level, gid, group_rows))
            else:
                non_prioritized_games.append((max_level, gid, group_rows))

        # レベルアップしているものを到達レベルが高い順にソート
        prioritized_games.sort(key=lambda x: x[0], reverse=True)

        # 優先度順に結合
        sorted_rows = []
        for _, _, group_rows in prioritized_games + non_prioritized_games:
            sorted_rows.extend(group_rows)

        # 最大30000行まで制限
        selected_rows = sorted_rows[:max_rows_per_split]

        print(f'  元: {len(rows)} 行, 選択: {len(selected_rows)} 行')
        print(f'  レベルアップあり: {len(prioritized_games)} game_id, なし: {len(non_prioritized_games)} game_id')

        if len(selected_rows) > 0:
            # has_level_up, max_levelは内部用なので削除
            cleaned_rows = []
            for row in selected_rows:
                cleaned_row = {
                    'frame': row['frame'],
                    'game': row['game'],
                    'game_id': row['game_id'],
                    'current_action': row['current_action'],
                    'step': row['step'],
                    'level': row['level']
                }
                cleaned_rows.append(cleaned_row)

            dataset_dict[split_name] = Dataset.from_list(cleaned_rows)

    # DatasetDictとして保存
    final_dataset = DatasetDict(dataset_dict)

    print(f'\nデータセットを {args.output} に保存中...')
    final_dataset.save_to_disk(args.output)
    print(f'保存完了: {args.output}')

    # サンプルデータを表示
    if len(dataset_dict) > 0:
        print('\n--- サンプルデータ ---')
        first_split = list(dataset_dict.keys())[0]
        sample = dataset_dict[first_split][0]
        print(f'Split: {first_split}')
        print(f'Dataset: {dataset_dict[first_split]}')
        print(f'サンプル keys: {list(sample.keys())}')
        print(f'サンプル: {sample}')

    # Hugging Face Hubにアップロード
    if args.upload:
        print(f'\n{args.repo_id} にアップロード中...')

        # split名の"-"を"_"に変換
        upload_dataset = DatasetDict()
        for split_name, dataset in final_dataset.items():
            new_split_name = split_name.replace('-', '_')
            upload_dataset[new_split_name] = dataset

        upload_dataset.push_to_hub(args.repo_id)
        print('アップロード完了!')


if __name__ == '__main__':
    main()
