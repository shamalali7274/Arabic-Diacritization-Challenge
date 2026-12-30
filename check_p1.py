"""تشغيل على البيانات الحقيقية:  python check_p1.py"""
import pandas as pd

from baseline import WordBaseline
from data import ArabicText, DataPipeline, Encoder


class Person1Report:
    def __init__(self, pipeline: DataPipeline) -> None:
        self.pipeline = pipeline

    @staticmethod
    def total_der(predictions: list[str], references: list[str]) -> float:
        """رقم تقريبي للفحص فقط. الرسمي من evaluate.py."""
        wrong = total = 0
        for pred, ref in zip(predictions, references):
            chars, truth = ArabicText.split(ref)
            guess = ArabicText.split(pred)[1]
            for c, t, g in zip(chars, truth, guess):
                if c in ArabicText.LETTERS:
                    total += 1
                    wrong += t != g
        return 100 * wrong / max(total, 1)

    def run(self) -> None:
        raw = self.pipeline.load("train")
        train, val = self.pipeline.texts("train"), self.pipeline.texts("val")
        test = self.pipeline.load("test")
        print(f"train: {len(raw)} -> {len(train)} بعد التنظيف | val: {len(val)} | test: {len(test)}")

        samples = self.pipeline.samples(train)
        print(f"مقاطع التدريب: {len(samples)}")
        for label_id, count in sorted(self.pipeline.label_distribution(samples).items()):
            names = "+".join(f"U+{ord(c):04X}" for c in Encoder.LABELS[label_id]) or "بلا حركة"
            print(f"  {label_id:2d} {names}: {count}")

        baseline = WordBaseline().fit(train)
        stripped = [ArabicText.strip(t) for t in val]
        print(f"baseline Total DER على val: {self.total_der(baseline.predict(stripped), val):.2f}")

        predictions = baseline.predict(test["text"].tolist())
        for original, pred in zip(test["text"], predictions):
            assert ArabicText.strip(original) == ArabicText.strip(pred), "الحروف تغيرت"
        pd.DataFrame({"id": test["id"], "text": predictions}).to_csv(
            "p1_baseline.csv", index=False, encoding="utf-8")
        print("انحفظ p1_baseline.csv")


if __name__ == "__main__":
    Person1Report(DataPipeline()).run()
