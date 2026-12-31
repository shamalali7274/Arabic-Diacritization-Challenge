"""الشخص 2: تدريب الـ BiLSTM وتقييمه على val.

مثال:  python train.py --name p2_exp01 --note "الإعدادات الأساسية" --submit
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from bilstm import BiLSTMDiacritizer
from data import ArabicText, Chunker, DataCleaner, DataPipeline, Encoder, Sample
from official_metric import evaluate
from postprocess import DictionaryCorrector, WordDictionary


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collate(batch: list[Sample]):
    ids = pad_sequence([torch.tensor(s.input_ids) for s in batch], batch_first=True,
                       padding_value=Encoder.PAD)
    labels = pad_sequence([torch.tensor(s.label_ids) for s in batch], batch_first=True,
                          padding_value=Encoder.IGNORE)
    return ids, labels, torch.tensor([len(s.input_ids) for s in batch])


class Predictor:
    """من نص خام لنص مشكول."""

    def __init__(self, model: nn.Module, pipeline: DataPipeline, device: str,
                 batch_size: int = 128) -> None:
        self.model, self.pipeline = model, pipeline
        self.device, self.batch_size = device, batch_size

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[str]:
        self.model.eval()
        per_text = [self.pipeline.inference_chunks(t) for t in texts]
        chunks = [c for text_chunks in per_text for c in text_chunks]
        outputs: list[list[int]] = []
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start:start + self.batch_size]
            lengths = torch.tensor([len(c) for c in batch])
            ids = pad_sequence([torch.tensor(c) for c in batch], batch_first=True)
            best = self.model(ids.to(self.device), lengths).argmax(-1).cpu()
            outputs.extend(row[:n].tolist() for row, n in zip(best, lengths))
        iterator = iter(outputs)
        results = []
        for text, text_chunks in zip(texts, per_text):
            labels = [label for _ in text_chunks for label in next(iterator)]
            results.append(self.pipeline.encoder.decode(text, labels))
        return results


class Trainer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipeline = DataPipeline(args.data_dir, DataCleaner(args.min_ratio),
                                     Chunker(args.max_len))
        encoder = self.pipeline.encoder
        self.model = BiLSTMDiacritizer(encoder.num_chars, encoder.num_labels, args.embed_dim,
                                       args.hidden, args.layers, args.dropout).to(self.device)
        self.predictor = Predictor(self.model, self.pipeline, self.device)
        self.checkpoint = Path("checkpoints") / f"{args.name}.pt"

    def train_epoch(self, loader, optimizer, loss_fn) -> float:
        self.model.train()
        loss_sum = count = 0
        for ids, labels, lengths in loader:
            ids, labels = ids.to(self.device), labels.to(self.device)
            logits = self.model(ids, lengths)
            loss = loss_fn(logits.flatten(0, 1), labels.flatten())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
            letters = (labels != Encoder.IGNORE).sum().item()
            loss_sum += loss.item() * letters
            count += letters
        return loss_sum / count

    def run(self) -> None:
        args = self.args
        train_texts = self.pipeline.texts("train")
        if args.limit:
            train_texts = train_texts[:args.limit]
        val_refs = self.pipeline.texts("val")  # المرجع الخام متل الدفتر الرسمي
        val_inputs = [ArabicText.strip(t) for t in val_refs]

        loader = DataLoader(self.pipeline.samples(train_texts), batch_size=args.batch_size,
                            shuffle=True, collate_fn=collate)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
        loss_fn = nn.CrossEntropyLoss(ignore_index=Encoder.IGNORE)
        parameters = sum(p.numel() for p in self.model.parameters())
        print(f"device={self.device} | parameters={parameters:,} | batches={len(loader)}")

        self.checkpoint.parent.mkdir(exist_ok=True)
        best, best_epoch, started = float("inf"), 0, time.time()
        for epoch in range(1, args.epochs + 1):
            loss = self.train_epoch(loader, optimizer, loss_fn)
            scores = evaluate(val_refs, self.predictor.predict(val_inputs))
            scheduler.step(scores["total_der"])
            print(f"epoch {epoch:2d} | loss {loss:.4f} | "
                  + " | ".join(f"{k} {v:.2f}" for k, v in scores.items()))
            if scores["total_der"] < best:
                best, best_epoch = scores["total_der"], epoch
                torch.save({"model": self.model.state_dict(), "args": vars(args)}, self.checkpoint)
            elif epoch - best_epoch >= args.patience:
                print("وقف مبكر: ما عاد في تحسن")
                break

        state = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        minutes = (time.time() - started) / 60
        self.report(train_texts, val_inputs, val_refs, best_epoch, minutes)

    def report(self, train_texts, val_inputs, val_refs, best_epoch: int, minutes: float) -> None:
        """بيقيس أحسن نسخة مع القاموس وبدونه، وبيسجل الاثنين."""
        corrector = DictionaryCorrector(WordDictionary().fit(train_texts))
        predictions = self.predictor.predict(val_inputs)
        variants = {"model": predictions,
                    "model+dict": [corrector.correct(p) for p in predictions]}
        results = {k: evaluate(val_refs, v) for k, v in variants.items()}
        for variant, scores in results.items():
            self.log({"name": self.args.name, "note": self.args.note, "variant": variant,
                      **{k: round(v, 3) for k, v in scores.items()},
                      "best_epoch": best_epoch, "minutes": round(minutes, 1),
                      **{k: getattr(self.args, k) for k in
                         ("embed_dim", "hidden", "layers", "dropout", "lr", "batch_size",
                          "max_len", "min_ratio", "seed", "limit")}})
            print(variant, {k: round(v, 2) for k, v in scores.items()})

        if self.args.submit:
            best = min(results, key=lambda k: results[k]["total_der"])
            test = self.pipeline.load("test")
            output = self.predictor.predict(test["text"].astype(str).tolist())
            if best == "model+dict":
                output = [corrector.correct(p) for p in output]
            path = f"{self.args.name}.csv"
            pd.DataFrame({"id": test["id"], "text": output}).to_csv(path, index=False,
                                                                   encoding="utf-8")
            print(f"انحفظ {path} ({best})")

    @staticmethod
    def log(row: dict, path: str = "experiments.csv") -> None:
        new = not Path(path).exists()
        with open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            if new:
                writer.writeheader()
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="مثلاً p2_exp01")
    parser.add_argument("--note", default="", help="شو غيرت وليش")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=200)
    parser.add_argument("--min-ratio", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="للتجربة السريعة فقط")
    parser.add_argument("--submit", action="store_true", help="توقع test بأحسن نسخة")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    set_seed(arguments.seed)
    Trainer(arguments).run()
