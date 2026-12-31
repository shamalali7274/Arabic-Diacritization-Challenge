"""الشخص 2: موديل BiLSTM على مستوى المحرف (مدرب من الصفر)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMDiacritizer(nn.Module):
    """لكل محرف بيطلع درجة لكل صنف تشكيل (15 صنف)."""

    def __init__(self, num_chars: int, num_labels: int, embed_dim: int = 128,
                 hidden: int = 256, layers: int = 3, dropout: float = 0.3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_chars, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden, layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(2 * hidden, num_labels)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(ids))
        # pack حتى الـ LSTM العكسي ما يقرأ الحشو
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        states, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True,
                                        total_length=ids.size(1))
        return self.output(self.dropout(states))
