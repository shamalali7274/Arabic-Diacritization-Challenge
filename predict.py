"""تقييم موديل أو أكتر على val، وتوليد ملف التسليم.

مثال:  python predict.py checkpoints/p2_exp05.pt checkpoints/p3_exp01.pt --weights 2 1 --out p3_ens01.csv
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch

from data import ArabicText, DataPipeline
from ensemble import Ensemble, load_model
from official_metric import evaluate
from postprocess import DictionaryCorrector, WordDictionary
from train import Predictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--weights", nargs="+", type=float, help="وزن لكل موديل")
    parser.add_argument("--out", help="اسم ملف التسليم")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = DataPipeline()
    models = [load_model(p, pipeline.encoder, device) for p in args.checkpoints]
    predictor = Predictor(Ensemble(models, args.weights).eval(), pipeline, device)
    corrector = DictionaryCorrector(WordDictionary().fit(pipeline.texts("train")))

    # منقيس على val مع القاموس وبدونه، ومنختار الأحسن
    val = pipeline.texts("val")
    plain = predictor.predict([ArabicText.strip(t) for t in val])
    scores = {"model": evaluate(val, plain),
              "model+dict": evaluate(val, [corrector.correct(p) for p in plain])}
    for name, result in scores.items():
        print(name, {k: round(v, 3) for k, v in result.items()})
    best = min(scores, key=lambda k: scores[k]["total_der"])

    if args.out:
        test = pipeline.load("test")
        texts = predictor.predict(test["text"].astype(str).tolist())
        if best == "model+dict":
            texts = [corrector.correct(p) for p in texts]
        pd.DataFrame({"id": test["id"], "text": texts}).to_csv(args.out, index=False,
                                                              encoding="utf-8")
        print(f"انحفظ {args.out} ({best})")


if __name__ == "__main__":
    main()
