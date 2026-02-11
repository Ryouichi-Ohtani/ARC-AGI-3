# -*- coding: utf-8 -*-
"""
Decoder-only Transformerベースのフレーム予測モデル (GPT-style)
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding2D(nn.Module):
    """2D位置エンコーディング（64x64画像用）"""

    def __init__(self, d_model, height=64, width=64):
        super().__init__()
        self.d_model = d_model
        self.height = height
        self.width = width

        # d_modelを2分割: 前半がrow用、後半がcol用
        assert d_model % 2 == 0, "d_model must be even for 2D positional encoding"
        d_row = d_model // 2
        d_col = d_model // 2

        # Row用のpositional encoding
        pe_row = torch.zeros(height, d_row)
        position_row = torch.arange(0, height, dtype=torch.float).unsqueeze(1)
        div_term_row = torch.exp(torch.arange(
            0, d_row, 2).float() * (-math.log(10000.0) / d_row))
        pe_row[:, 0::2] = torch.sin(position_row * div_term_row)
        pe_row[:, 1::2] = torch.cos(position_row * div_term_row)

        # Col用のpositional encoding
        pe_col = torch.zeros(width, d_col)
        position_col = torch.arange(0, width, dtype=torch.float).unsqueeze(1)
        div_term_col = torch.exp(torch.arange(
            0, d_col, 2).float() * (-math.log(10000.0) / d_col))
        pe_col[:, 0::2] = torch.sin(position_col * div_term_col)
        pe_col[:, 1::2] = torch.cos(position_col * div_term_col)

        # (height, width, d_model)のpositional encoding tableを作成
        pe_2d = torch.zeros(height, width, d_model)
        for i in range(height):
            for j in range(width):
                pe_2d[i, j, :d_row] = pe_row[i]
                pe_2d[i, j, d_row:] = pe_col[j]

        # flatten to (height*width, d_model) = (4096, d_model)
        pe_2d = pe_2d.view(-1, d_model)  # (4096, d_model)

        # action token用のpositional encoding (学習可能にする)
        pe_action = torch.zeros(1, d_model)

        # 結合: [action_pe, pixel_pe_0, ..., pixel_pe_4095]
        pe_full = torch.cat([pe_action, pe_2d], dim=0)  # (4097, d_model)
        pe_full = pe_full.unsqueeze(0)  # (1, 4097, d_model)

        self.register_buffer('pe', pe_full)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        Returns:
            x + pe: (batch_size, seq_len, d_model)
        """
        return x + self.pe[:, :x.size(1), :]


class FramePredictionTransformer(nn.Module):
    """
    フレーム予測用のDecoder-only Transformerモデル (GPT-style)

    Input: [action, pixel_0, ..., pixel_4095] (4097 tokens)
    Output: [action', pixel_0', ..., pixel_4095'] (4097 tokens)
    Loss計算: pixel部分のみ（actionは無視）
    """

    def __init__(
        self,
        num_colors=16,
        num_actions=9,
        d_model=512,
        nhead=8,
        num_layers=6,
        dim_feedforward=2048,
        dropout=0.05
    ):
        """
        Args:
            num_colors: 色の数（デフォルト16）
            num_actions: アクションの数（デフォルト9）
            d_model: モデルの次元数
            nhead: アテンションヘッド数
            num_layers: Transformer層数
            dim_feedforward: フィードフォワード層の次元数
            dropout: ドロップアウト率
        """
        super().__init__()
        self.d_model = d_model
        self.num_colors = num_colors
        self.num_actions = num_actions

        # pixel埋め込み (0-15)
        self.pixel_embedding = nn.Embedding(num_colors, d_model)

        # action埋め込み (0-8) - 全トークンに加算する
        self.action_embedding = nn.Embedding(num_actions, d_model)

        # 2D位置エンコーディング
        self.pos_encoder = PositionalEncoding2D(d_model, height=64, width=64)

        # Decoder-only Transformer (GPT-style: self-attention + FFN のスタック)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 出力層（pixel値を予測: 0-15）
        self.output_layer = nn.Linear(d_model, num_colors)

    def forward(self, frame, action):
        """
        Args:
            frame: (batch_size, 4096) - 現在のフレーム
            action: (batch_size,) - 現在のアクション

        Returns:
            (batch_size, 4097, vocab_size) - 各トークンの確率分布
        """
        batch_size = frame.size(0)
        device = frame.device

        # pixel部分を埋め込み (batch_size, 4096, d_model)
        pixel_embed = self.pixel_embedding(frame)

        # action embeddingを全pixel tokenに加算
        action_embed = self.action_embedding(action)  # (batch_size, d_model)
        action_embed_expanded = action_embed.unsqueeze(
            1).expand(-1, 4096, -1)  # (batch_size, 4096, d_model)

        # pixel embeddingにaction embeddingを加算
        pixel_embed = pixel_embed + action_embed_expanded

        # action token用（先頭に配置）
        action_token_embed = action_embed.unsqueeze(
            1)  # (batch_size, 1, d_model)

        # Input sequence: [action_token, pixel_0+action, pixel_1+action, ..., pixel_4095+action]
        # (batch_size, 4097, d_model)
        embedded = torch.cat([action_token_embed, pixel_embed], dim=1)

        # 位置エンコーディングを追加
        embedded = self.pos_encoder(embedded)

        # Transformerに通す (self-attention + FFN)
        # 1フレーム先予測なのでcausal maskは不要（全トークンを並列に予測）
        output = self.transformer(embedded)

        # 出力層 (batch_size, 4097, vocab_size)
        logits = self.output_layer(output)

        return logits

    def generate(self, frame, action):
        """
        推論用メソッド

        Args:
            frame: (batch_size, 4096) - 現在のフレーム
            action: (batch_size,) - 現在のアクション

        Returns:
            (batch_size, 4096) - 予測された次のフレーム
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(frame, action)
            # pixel部分のみを取得 (インデックス1以降)
            pixel_logits = logits[:, 1:, :]  # (batch_size, 4096, 16)
            predicted_frame = torch.argmax(pixel_logits, dim=-1)
        return predicted_frame
