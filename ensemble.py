"""الشخص 3: تحميل الموديلات المدربة ودمجها بمتوسط الاحتمالات."""
from __future__ import annotations

import torch
from torch import nn

from bilstm import BiLSTMDiacritizer
from data import Encoder
from transformer import DiacriticTransformer


def load_model(path: str, encoder: Encoder, device: str) -> nn.Module:
    """بيقرأ checkpoint من train.py أو train_transformer.py."""
    state = torch.load(path, map_location=device, weights_only=True)
    args = state["args"]  # إعدادات التدريب محفوظة مع الأوزان
    if args.get("arch") == "transformer":
        model = DiacriticTransformer(encoder.num_chars, encoder.num_labels, args["embed_dim"],
                                     layers=args["layers"], dropout=args["dropout"])
    else:
        model = BiLSTMDiacritizer(encoder.num_chars, encoder.num_labels, args["embed_dim"],
                                  args["hidden"], args["layers"], args["dropout"])
    model.load_state_dict(state["model"])
    return model.to(device).eval()


class Ensemble(nn.Module):
    """بيتصرف متل موديل واحد، فبيشتغل مع Predictor تبع train.py مباشرة."""

    def __init__(self, models: list[nn.Module], weights: list[float] | None = None) -> None:
        super().__init__()
        weights = weights or [1.0] * len(models)
        if not models or len(weights) != len(models):
            raise ValueError("لازم وزن لكل موديل")
        self.models = nn.ModuleList(models)
        self.weights = [w / sum(weights) for w in weights]  # مجموعهم 1

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return sum(w * m(ids, lengths).softmax(dim=-1) for m, w in zip(self.models, self.weights))
