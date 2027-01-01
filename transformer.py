"""الشخص 3: Transformer encoder على مستوى الحرف، مبني من الصفر (بدون pretrained)."""
from __future__ import annotations

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """بيضيف لكل حرف معلومة عن مكانه بالجملة، لأنو الـ attention لحاله ما بيعرف الترتيب."""

    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = torch.sin(position * frequency)
        table[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("table", table)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.table[: x.size(1)]


class DiacriticTransformer(nn.Module):
    """input_ids [B,T]  ->  logits [B,T,num_labels]"""

    def __init__(self, num_chars: int, num_labels: int, d_model: int = 256, heads: int = 8,
                 layers: int = 4, dropout: float = 0.1, max_len: int = 512, pad_id: int = 0) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(num_chars, d_model, padding_idx=pad_id)
        self.position = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=4 * d_model,
                                           dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        self.output = nn.Linear(d_model, num_labels)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        # lengths ما منحتاجها (الـ PAD منعرفه من input_ids)، بس موجودة ليكون الاستدعاء متل الـ BiLSTM
        x = self.dropout(self.position(self.embedding(input_ids)))
        x = self.encoder(x, src_key_padding_mask=input_ids == self.pad_id)  # تجاهل الـ PAD
        return self.output(x)
