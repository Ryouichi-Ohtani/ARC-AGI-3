# -*- coding: utf-8 -*-
"""
トレーナークラス
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import os
import numpy as np
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

# 16色のカラーパレット
KEY_COLORS = {
    0: "#FFFFFF",   # White
    1: "#CCCCCC",   # Light Gray
    2: "#999999",   # Gray
    3: "#666666",   # Dark Gray
    4: "#333333",   # Darker Gray
    5: "#000000",   # Black
    6: "#E53AA3",   # Pink
    7: "#FF7BCC",   # Light Pink
    8: "#F93C31",   # Red
    9: "#1E93FF",   # Blue
    10: "#88D8F1",  # Light Blue
    11: "#FFDC00",  # Yellow
    12: "#FF851B",  # Orange
    13: "#921231",  # Dark Red
    14: "#4FCC30",  # Green
    15: "#A356D6"   # Purple
}


def hex_to_rgb(hex_color):
    """HEXカラーコードをRGBタプルに変換"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def apply_color_palette(img_array):
    """
    (H, W)の配列(値は0-15)をカラーパレットを使って(H, W, 3)のRGB画像に変換
    """
    h, w = img_array.shape
    rgb_img = np.zeros((h, w, 3), dtype=np.uint8)

    for color_id in range(16):
        mask = img_array == color_id
        rgb_color = hex_to_rgb(KEY_COLORS[color_id])
        rgb_img[mask] = rgb_color

    return rgb_img


class Trainer:
    """
    フレーム予測モデルのトレーナー
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader=None,
        lr=1e-4,
        weight_decay=0.01,
        device='cuda',
        checkpoint_dir='checkpoints',
        log_dir='logs',
        save_model=False,
        writer=None
    ):
        """
        Args:
            model: 訓練するモデル
            train_loader: 訓練用DataLoader
            val_loader: 検証用DataLoader（オプション）
            lr: 学習率
            weight_decay: 重み減衰
            device: 使用するデバイス
            checkpoint_dir: チェックポイント保存ディレクトリ
            log_dir: ログ（予測画像）保存ディレクトリ
            save_model: モデルを保存するかどうか
            writer: TensorBoard SummaryWriter（オプション）
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.save_model = save_model
        self.writer = writer

        # オプティマイザー
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # 損失関数
        self.criterion = nn.CrossEntropyLoss()

        # ディレクトリを作成
        if save_model:
            os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

    def validate(self):
        """検証"""
        if self.val_loader is None:
            return None, None

        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            for batch in pbar:
                # データをデバイスに移動
                frame = batch['frame'].to(self.device)
                action = batch['action'].to(self.device)
                target = batch['target'].to(self.device)

                # 順伝播
                logits = self.model(frame, action)

                # 損失計算（pixel部分のみ）
                # logits: (batch_size, 4097, 16)
                # pixel部分: logits[:, 1:, :] (インデックス1以降)
                pixel_logits = logits[:, 1:, :]  # (batch_size, 4096, 16)
                loss = self.criterion(
                    pixel_logits.reshape(-1, self.model.num_colors),
                    target.reshape(-1)
                )

                # 統計
                total_loss += loss.item()
                pred = torch.argmax(pixel_logits, dim=-1)
                correct += (pred == target).sum().item()
                total += target.numel()

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{correct / total:.4f}'
                })

        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total
        return avg_loss, accuracy

    def save_predictions(self, iteration, num_samples=4):
        """予測結果をPNG画像として保存"""
        if self.val_loader is None:
            return

        self.model.eval()
        with torch.no_grad():
            # 最初のバッチを取得
            batch = next(iter(self.val_loader))
            frame = batch['frame'].to(self.device)
            action = batch['action'].to(self.device)
            target = batch['target'].to(self.device)

            # 予測
            logits = self.model(frame, action)
            pixel_logits = logits[:, 1:, :]  # (batch_size, 4096, 16)
            pred = torch.argmax(pixel_logits, dim=-1)

            # 保存するサンプル数を制限
            num_samples = min(num_samples, frame.size(0))

            for i in range(num_samples):
                # (4096,) -> (64, 64) に reshape
                current_img = frame[i].cpu().numpy().reshape(64, 64)
                target_img = target[i].cpu().numpy().reshape(64, 64)
                pred_img = pred[i].cpu().numpy().reshape(64, 64)

                # カラーパレットを適用 (64, 64) -> (64, 64, 3)
                current_rgb = apply_color_palette(current_img)
                target_rgb = apply_color_palette(target_img)
                pred_rgb = apply_color_palette(pred_img)

                # 3つの画像を横に並べる (64, 192, 3)
                combined = np.hstack([current_rgb, target_rgb, pred_rgb])

                # PIL Imageとして保存（イテレーション番号を使用）
                img = Image.fromarray(combined, mode='RGB')
                save_path = os.path.join(
                    self.log_dir, f'iter_{iteration}_sample_{i}.png')
                img.save(save_path)

        print(f'予測画像を保存しました: {self.log_dir}')

    def train(self, num_epochs, save_every=1, val_interval=100, val_loss_threshold=None, val_acc_threshold=None, patience=10, stage_name=''):
        """
        複数エポック訓練

        Args:
            num_epochs: エポック数
            save_every: チェックポイント保存間隔（エポック数）
            val_interval: 検証実行間隔（イテレーション数）
            val_loss_threshold: val lossがこの値を下回ったら訓練を終了（Noneの場合は無視）
            val_acc_threshold: val accがこの値を上回ったら訓練を終了（Noneの場合は無視）
            patience: Early stopping patience（この回数validationして改善しなければ中止）
            stage_name: ステージ名（TensorBoard記録用）

        Returns:
            (最終val loss, 最終val acc, 完了までのイテレーション数, 閾値到達フラグ)のタプル
        """
        best_val_loss = float('inf')
        final_val_loss = None
        final_val_acc = None
        global_step = 0
        start_step = 0  # このステージの開始イテレーション
        threshold_reached = False  # 閾値到達フラグ
        patience_counter = 0  # early stopping用カウンター

        for epoch in range(num_epochs):
            print(f'\nEpoch {epoch + 1}/{num_epochs}')

            # 訓練（イテレーションごとに検証チェック）
            self.model.train()
            epoch_loss = 0
            epoch_correct = 0
            epoch_total = 0

            pbar = tqdm(self.train_loader, desc='Training')
            for batch_idx, batch in enumerate(pbar):
                # データをデバイスに移動
                frame = batch['frame'].to(self.device)
                action = batch['action'].to(self.device)
                target = batch['target'].to(self.device)

                # 順伝播
                logits = self.model(frame, action)

                # 損失計算（pixel部分のみ、actionは除外）
                # logits: (batch_size, 4097, 16)
                # pixel部分: logits[:, 1:, :] (インデックス1以降)
                pixel_logits = logits[:, 1:, :]  # (batch_size, 4096, 16)
                loss = self.criterion(
                    pixel_logits.reshape(-1, self.model.num_colors),
                    target.reshape(-1)
                )

                # 逆伝播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # 統計（このバッチの結果）
                epoch_loss += loss.item()
                pred = torch.argmax(pixel_logits, dim=-1)
                batch_correct = (pred == target).sum().item()
                batch_total = target.numel()
                epoch_correct += batch_correct
                epoch_total += batch_total

                # このバッチのaccuracy
                batch_acc = batch_correct / batch_total
                # エポック全体のaccuracy（累積）
                epoch_acc = epoch_correct / epoch_total

                pbar.set_postfix({
                    'batch_loss': f'{loss.item():.4f}',
                    'batch_acc': f'{batch_acc:.4f}',
                    'epoch_acc': f'{epoch_acc:.4f}'
                })

                global_step += 1

                # TensorBoardに記録（訓練）
                if self.writer is not None:
                    self.writer.add_scalar(
                        f'{stage_name}/train_loss_iter', loss.item(), global_step)
                    self.writer.add_scalar(
                        f'{stage_name}/train_acc_iter', batch_acc, global_step)

                # 検証（val_interval毎に実行）
                if self.val_loader is not None and global_step % val_interval == 0:
                    print(f'\n[Iter {global_step}] 検証を実行中...')
                    val_loss, val_acc = self.validate()
                    print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
                    final_val_loss = val_loss
                    final_val_acc = val_acc

                    # TensorBoardに記録（検証）
                    if self.writer is not None:
                        self.writer.add_scalar(
                            f'{stage_name}/val_loss', val_loss, global_step)
                        self.writer.add_scalar(
                            f'{stage_name}/val_acc', val_acc, global_step)

                    # ベストモデルを保存 & Early stopping判定
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0  # 改善したのでリセット
                        if self.save_model:
                            self.save_checkpoint(
                                'best_model.pt', epoch, val_loss)
                            print(
                                f'Best model saved! Val Loss: {val_loss:.4f}')
                        else:
                            print(f'Best Val Loss: {val_loss:.4f}')
                    else:
                        patience_counter += 1
                        print(
                            f'Val loss did not improve. Patience: {patience_counter}/{patience}')

                    # Patienceを超えたらジョブを中止
                    if patience_counter >= patience:
                        print(
                            f'\nEarly stopping: Val lossが{patience}回連続で改善しませんでした。')
                        print(f'Best Val Loss: {best_val_loss:.4f}')
                        iterations_taken = global_step - start_step
                        return final_val_loss, final_val_acc, iterations_taken, False

                    # 予測画像を保存
                    self.save_predictions(global_step, num_samples=4)

                    # 閾値チェック（どちらかが満たされたら終了）
                    should_stop = False

                    if val_loss_threshold is not None and val_loss < val_loss_threshold:
                        print(
                            f'Val Loss {val_loss:.4f} が閾値 {val_loss_threshold:.4f} を下回りました')
                        should_stop = True

                    if val_acc_threshold is not None:
                        print(
                            f'[DEBUG] val_acc={val_acc:.10f}, threshold={val_acc_threshold:.10f}, check={val_acc >= val_acc_threshold}')
                        if val_acc >= val_acc_threshold:
                            print(
                                f'Val Acc {val_acc:.4f} が閾値 {val_acc_threshold:.4f} に到達しました')
                            should_stop = True

                    if should_stop:
                        print(f'イテレーション {global_step} で訓練を終了します')
                        iterations_taken = global_step - start_step
                        threshold_reached = True
                        return final_val_loss, final_val_acc, iterations_taken, threshold_reached

                    # 訓練モードに戻す
                    self.model.train()

            train_loss = epoch_loss / len(self.train_loader)
            train_acc = epoch_correct / epoch_total
            print(
                f'Epoch {epoch + 1} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}')

            # 定期的にチェックポイントを保存
            if self.save_model and (epoch + 1) % save_every == 0:
                current_loss = final_val_loss if final_val_loss is not None else train_loss
                checkpoint_name = f'checkpoint_epoch_{epoch + 1}.pt'
                self.save_checkpoint(checkpoint_name, epoch, current_loss)

        # 最後に検証を実行（まだ実行していない場合）
        if self.val_loader is not None:
            print('\n最終検証を実行中...')
            final_val_loss, final_val_acc = self.validate()
            print(
                f'Final Val Loss: {final_val_loss:.4f}, Val Acc: {final_val_acc:.4f}')
            self.save_predictions(global_step, num_samples=4)

        iterations_taken = global_step - start_step
        return final_val_loss, final_val_acc, iterations_taken, threshold_reached

    def save_checkpoint(self, filename, epoch, loss):
        """チェックポイントを保存"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss
        }
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, path)

    def load_checkpoint(self, filename):
        """チェックポイントを読み込み"""
        path = os.path.join(self.checkpoint_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return checkpoint['epoch'], checkpoint['loss']
