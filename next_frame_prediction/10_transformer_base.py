# -*- coding: utf-8 -*-
"""
hf_datasetをdatasetsクラスで読み込む

標準的なtransformerでnext frame予測を行う

input: 現在のframe 64x64x1 + current_action
output: 次のframe 64x64x1 + current_action (これはloss計算には使わない)

splitとして、
as66-0を学習
as66-1を学習
...
みたいにして、継続事前学習でvalidation lossが下がる速さを評価する

"""

import argparse
import torch
import os
from datetime import datetime
from datasets import load_from_disk
from torch.utils.tensorboard import SummaryWriter
from src.dataloader import create_dataloader
from src.model import FramePredictionTransformer
from src.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description='Transformerベースのフレーム予測訓練')
    parser.add_argument('--dataset_path', type=str, default='hf_dataset',
                        help='データセットのパス')
    parser.add_argument('--splits', type=str, nargs='+', default=None,
                        help='継続学習で使うsplit名のリスト（例: as66-0 as66-1 as66-2）')
    parser.add_argument('--train_split', type=str, default=None,
                        help='単一split訓練時のsplit名')
    parser.add_argument('--train_size', type=int, default=None,
                        help='訓練データのサイズ')
    parser.add_argument('--val_size', type=int, default=None,
                        help='検証データのサイズ')
    parser.add_argument('--val_interval', type=int, default=100,
                        help='検証を実行するイテレーション間隔')
    parser.add_argument('--val_loss_threshold', type=float, default=0.2,
                        help='次のsplitに進むためのval lossの閾値（この値を下回ったら次へ）')
    parser.add_argument('--val_acc_threshold', type=float, default=0.9999,
                        help='次のsplitに進むためのval accuracyの閾値（この値を上回ったら次へ）')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience（この回数validationして改善しなければ中止）')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='バッチサイズ')
    parser.add_argument('--num_epochs', type=int, default=10,
                        help='各splitあたりのエポック数')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学習率')
    parser.add_argument('--d_model', type=int, default=512,
                        help='モデルの次元数')
    parser.add_argument('--nhead', type=int, default=8,
                        help='アテンションヘッド数')
    parser.add_argument('--num_layers', type=int, default=6,
                        help='Transformer層数')
    parser.add_argument('--save_model', action='store_true',
                        help='モデルを保存する（デフォルトはオフ）')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='チェックポイント保存ディレクトリ')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='ログ（予測画像）保存ディレクトリ')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='使用するデバイス')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoaderのワーカー数')
    parser.add_argument('--random_split', action='store_true', default=True,
                        help='train/valをランダムに分割する（デフォルトTrue）')
    parser.add_argument('--no_random_split', action='store_false', dest='random_split',
                        help='train/valを順序通りに分割する')
    parser.add_argument('--seed', type=int, default=42,
                        help='ランダムシード')

    args = parser.parse_args()

    # タイムスタンプ付きログディレクトリを作成
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    condition_str = f'd{args.d_model}_h{args.nhead}_L{args.num_layers}'
    run_log_dir = os.path.join(args.log_dir, f'{timestamp}_{condition_str}')
    run_checkpoint_dir = os.path.join(
        args.checkpoint_dir, f'{timestamp}_{condition_str}')
    tensorboard_dir = os.path.join('runs', f'{timestamp}_{condition_str}')

    print(f'デバイス: {args.device}')
    print(f'ログディレクトリ: {run_log_dir}')
    print(f'チェックポイントディレクトリ: {run_checkpoint_dir}')
    print(f'TensorBoardディレクトリ: {tensorboard_dir}')

    # TensorBoard writerを作成
    writer = SummaryWriter(log_dir=tensorboard_dir)

    # 引数を保存
    import json
    args_dict = vars(args)
    args_path = os.path.join(tensorboard_dir, 'args.json')
    os.makedirs(tensorboard_dir, exist_ok=True)
    with open(args_path, 'w', encoding='utf-8') as f:
        json.dump(args_dict, f, indent=2, ensure_ascii=False)
    print(f'実行引数を保存: {args_path}')

    # モデルを作成
    print('\nモデルを初期化中...')
    model = FramePredictionTransformer(
        num_colors=16,
        num_actions=9,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers
    )

    # パラメータ数を表示
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel()
                           for p in model.parameters() if p.requires_grad)
    print(f'総パラメータ数: {total_params:,}')
    print(f'訓練可能パラメータ数: {trainable_params:,}')

    # 継続学習モード
    if args.splits:
        print(f'\n継続学習モード: {len(args.splits)} splitsで訓練')
        print(f'Splits: {args.splits}')

        for stage_idx, split_name in enumerate(args.splits):
            print(f'\n{"="*60}')
            print(f'Stage {stage_idx + 1}/{len(args.splits)}: {split_name}')
            print(f'{"="*60}')

            # DataLoaderを作成（train/valに分割）
            split_mode = 'ランダム分割' if args.random_split else '順序分割'
            print(
                f'データを読み込み中... (train_size={args.train_size}, val_size={args.val_size}, {split_mode})')
            train_loader, val_loader = create_dataloader(
                args.dataset_path,
                split_name,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                train_size=args.train_size,
                val_size=args.val_size,
                random_split=args.random_split,
                seed=args.seed
            )

            print(f'Train samples: {len(train_loader.dataset)}')
            print(f'Val samples: {len(val_loader.dataset)}')

            # トレーナーを作成
            stage_checkpoint_dir = os.path.join(
                run_checkpoint_dir, f'stage_{stage_idx}_{split_name}')
            stage_log_dir = os.path.join(
                run_log_dir, f'stage_{stage_idx}_{split_name}')
            stage_name = f'stage_{stage_idx}_{split_name}'
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                lr=args.lr,
                device=args.device,
                checkpoint_dir=stage_checkpoint_dir,
                log_dir=stage_log_dir,
                save_model=args.save_model,
                writer=writer
            )

            # 訓練（val_loss_threshold と val_acc_threshold と patience を渡す）
            print(f'\nStage {stage_idx + 1} の訓練を開始...')
            final_val_loss, final_val_acc, iterations_taken, threshold_reached = trainer.train(
                num_epochs=args.num_epochs,
                save_every=1,
                val_interval=args.val_interval,
                val_loss_threshold=args.val_loss_threshold,
                val_acc_threshold=args.val_acc_threshold,
                patience=args.patience,
                stage_name=stage_name
            )

            # 結果を表示
            if final_val_loss is not None:
                print(
                    f'\nStage {stage_idx + 1} 完了! Final Val Loss: {final_val_loss:.4f}, Val Acc: {final_val_acc:.4f}, Iterations: {iterations_taken}')

                # TensorBoardに記録（レベルごとのイテレーション数）
                writer.add_scalar(
                    'level_vs_iterations/iterations_to_complete', iterations_taken, stage_idx)

                # 閾値到達チェック
                if not threshold_reached:
                    # 指定エポック終了しても閾値に到達できなかった場合はジョブを中止
                    print(
                        f'Val Loss {final_val_loss:.4f} >= 閾値 {args.val_loss_threshold:.4f}')
                    print(
                        f'Val Acc {final_val_acc:.4f} < 閾値 {args.val_acc_threshold:.4f}')
                    print(f'{args.num_epochs} エポック実行しましたが閾値に到達できませんでした。ジョブを中止します。')
                    writer.close()
                    return
                else:
                    # 閾値に到達したので次のsplitに進む
                    print('閾値に到達しました。次のsplitに進みます')
            else:
                print(
                    f'\nStage {stage_idx + 1} 完了! Iterations: {iterations_taken}')
                writer.add_scalar(
                    'level_vs_iterations/iterations_to_complete', iterations_taken, stage_idx)

        print('\n継続学習完了!')
        writer.close()

    # 単一split訓練モード
    elif args.train_split:
        print(f'\n単一split訓練モード: {args.train_split}')

        # DataLoaderを作成（train/valに分割）
        split_mode = 'ランダム分割' if args.random_split else '順序分割'
        print(
            f'データを読み込み中... (train_size={args.train_size}, val_size={args.val_size}, {split_mode})')
        train_loader, val_loader = create_dataloader(
            args.dataset_path,
            args.train_split,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            train_size=args.train_size,
            val_size=args.val_size,
            random_split=args.random_split,
            seed=args.seed
        )

        print(f'Train samples: {len(train_loader.dataset)}')
        print(f'Val samples: {len(val_loader.dataset)}')

        # トレーナーを作成
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=args.lr,
            device=args.device,
            checkpoint_dir=run_checkpoint_dir,
            log_dir=run_log_dir,
            save_model=args.save_model,
            writer=writer
        )

        # 訓練
        print('\n訓練を開始します...')
        final_val_loss, final_val_acc, iterations_taken, threshold_reached = trainer.train(
            num_epochs=args.num_epochs,
            save_every=1,
            val_interval=args.val_interval,
            val_loss_threshold=None,  # 単一splitモードでは閾値による早期終了を行わない
            val_acc_threshold=None,
            patience=args.patience,
            stage_name='single_split'
        )

        if final_val_loss is not None:
            print(
                f'\n訓練完了! Final Val Loss: {final_val_loss:.4f}, Val Acc: {final_val_acc:.4f}, Iterations: {iterations_taken}')
        else:
            print(f'\n訓練完了! Iterations: {iterations_taken}')

        writer.close()

    else:
        print('エラー: --splits または --train_split を指定してください')
        return


if __name__ == '__main__':
    main()
