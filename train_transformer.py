
from __future__ import annotations

import sys

from train import Predictor, Trainer, parse_args, set_seed
from transformer import DiacriticTransformer

# إعدادات افتراضية للـ Transformer، وأي قيمة بتكتبها بالأمر بتغلبها
DEFAULTS = ["--lr", "3e-4", "--embed-dim", "256", "--layers", "4", "--dropout", "0.1"]


class TransformerTrainer(Trainer):
    """كل شي متل Trainer، بس الموديل مختلف."""

    def __init__(self, args) -> None:
        super().__init__(args)  # بيجهز البيانات والـ device
        encoder = self.pipeline.encoder
        self.model = DiacriticTransformer(encoder.num_chars, encoder.num_labels, args.embed_dim,
                                          layers=args.layers, dropout=args.dropout).to(self.device)
        self.predictor = Predictor(self.model, self.pipeline, self.device)


if __name__ == "__main__":
    sys.argv[1:1] = DEFAULTS
    arguments = parse_args()
    arguments.arch = "transformer"              # بينحفظ بالـ checkpoint ليعرفه ensemble.py
    arguments.hidden = 4 * arguments.embed_dim  # حجم الـ feedforward، للتسجيل بس
    set_seed(arguments.seed)
    TransformerTrainer(arguments).run()
