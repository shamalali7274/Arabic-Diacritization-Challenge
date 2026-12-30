"""الشخص 1: قراءة البيانات، التنظيف، التقطيع، والترميز."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


class ArabicText:
    """عمليات أساسية على النص العربي المشكول."""

    LETTERS = "".join(chr(c) for c in [*range(0x0621, 0x063B), *range(0x0641, 0x064B), 0x0671])
    DIACRITICS = "".join(chr(c) for c in range(0x064B, 0x0653))
    SHADDA = "\u0651"
    TATWEEL = "\u0640"

    @classmethod
    def split(cls, text: str) -> tuple[list[str], list[str]]:
        """ترجع المحارف، ولكل محرف حركاته (نص مرتب أو فارغ)."""
        chars: list[str] = []
        marks: list[set[str]] = []
        for ch in text.replace(cls.TATWEEL, ""):
            if ch not in cls.DIACRITICS:
                chars.append(ch)
                marks.append(set())
            elif marks:
                marks[-1].add(ch)
        return chars, ["".join(sorted(m)) for m in marks]

    @classmethod
    def join(cls, chars: list[str], marks: list[str]) -> str:
        """عكس split. الحركات بتنحط على الحروف العربية فقط."""
        if len(chars) != len(marks):
            raise ValueError("عدد المحارف لازم يساوي عدد الحركات")
        return "".join(c + (m if c in cls.LETTERS else "") for c, m in zip(chars, marks))

    @classmethod
    def strip(cls, text: str) -> str:
        """النص بدون حركات ولا تطويل."""
        return "".join(cls.split(text)[0])

    @classmethod
    def marked_ratio(cls, text: str) -> float:
        """نسبة الحروف العربية اللي عليها حركة."""
        marks = [m for c, m in zip(*cls.split(text)) if c in cls.LETTERS]
        return sum(map(bool, marks)) / len(marks) if marks else 0.0


class Encoder:
    """ترميز ثابت، لا يعتمد على البيانات، فبيطلع نفسه عند الكل."""

    PAD, UNK = 0, 1
    IGNORE = -100  # محارف ما بتنحسب بالـ loss
    CHARS = ArabicText.LETTERS + " "
    _VOWELS = [c for c in ArabicText.DIACRITICS if c != ArabicText.SHADDA]
    LABELS = (
        [""]
        + _VOWELS
        + [ArabicText.SHADDA]
        # آخر حركة هي السكون، وما بتجتمع مع الشدة
        + ["".join(sorted(ArabicText.SHADDA + v)) for v in _VOWELS[:-1]]
    )

    def __init__(self) -> None:
        self._char_ids = {c: i for i, c in enumerate(self.CHARS, start=2)}
        self._label_ids = {label: i for i, label in enumerate(self.LABELS)}

    @property
    def num_chars(self) -> int:
        return len(self.CHARS) + 2

    @property
    def num_labels(self) -> int:
        return len(self.LABELS)

    def encode_chars(self, chars: list[str]) -> list[int]:
        return [self._char_ids.get(" " if c.isspace() else c, self.UNK) for c in chars]

    def encode_labels(self, chars: list[str], marks: list[str]) -> list[int]:
        """الكلمة اللي ما عليها أي حركة بتنهمل، لأنو ما منعرف تشكيلها."""
        ids = [self.IGNORE] * len(chars)
        word: list[int] = []
        for i, c in enumerate([*chars, " "]):
            if c.isspace():
                if any(marks[j] for j in word):
                    for j in word:
                        ids[j] = self._label_ids.get(marks[j], self.IGNORE)
                word = []
            elif c in ArabicText.LETTERS:
                word.append(i)
        return ids

    def decode(self, text: str, label_ids: list[int]) -> str:
        """بتركب توقعات الموديل على النص الأصلي."""
        chars = ArabicText.split(text)[0]
        return ArabicText.join(chars, [self.LABELS[i] for i in label_ids])


class Chunker:
    """تقطيع الجمل الطويلة عند الفراغ، بدون ما يضيع أي محرف."""

    def __init__(self, max_len: int = 200) -> None:
        if max_len < 1:
            raise ValueError("max_len لازم يكون موجب")
        self.max_len = max_len

    def spans(self, chars: list[str]) -> list[tuple[int, int]]:
        spans, start = [], 0
        while start < len(chars):
            end = min(start + self.max_len, len(chars))
            if end < len(chars):
                spaces = [i for i in range(start, end) if chars[i].isspace()]
                if spaces:
                    end = spaces[-1] + 1
            spans.append((start, end))
            start = end
        return spans


class TanweenStyle:
    """تنوين الفتح بينكتب إما على الألف (اً) أو على الحرف اللي قبلها (ًا)."""

    FATHATAN = "\u064B"
    ALEFS = "\u0627\u0649"

    @classmethod
    def _endings(cls, chars: list[str]):
        """أماكن الألف بآخر الكلمة."""
        for i in range(1, len(chars)):
            last = i + 1 == len(chars) or chars[i + 1] not in ArabicText.LETTERS
            if last and chars[i] in cls.ALEFS and chars[i - 1] in ArabicText.LETTERS:
                yield i

    @classmethod
    def detect(cls, texts: list[str]) -> bool | None:
        """True إذا الغالب على الألف، False إذا قبلها، None إذا ما في أمثلة."""
        on_alef = before = 0
        for text in texts:
            chars, marks = ArabicText.split(text)
            for i in cls._endings(chars):
                on_alef += marks[i] == cls.FATHATAN
                before += marks[i - 1] == cls.FATHATAN
        return on_alef > before if on_alef or before else None

    @classmethod
    def apply(cls, text: str, on_alef: bool) -> str:
        chars, marks = ArabicText.split(text)
        for i in cls._endings(chars):
            source, target = (i - 1, i) if on_alef else (i, i - 1)
            if marks[source] == cls.FATHATAN and marks[target] in ("", "\u064E"):
                marks[source], marks[target] = "", cls.FATHATAN
        return ArabicText.join(chars, marks)


class DataCleaner:
    """تنظيف بيانات التدريب فقط. val و test ما منلمسهم."""

    def __init__(self, min_ratio: float = 0.5, tanween_on_alef: bool | None = None) -> None:
        self.min_ratio = min_ratio
        self.tanween_on_alef = tanween_on_alef

    @staticmethod
    def normalize(text: str) -> str:
        """توحيد الفراغات وترتيب الحركات، وحذف الحركات المتعارضة."""
        chars, marks = ArabicText.split(" ".join(text.split()))
        valid = set(Encoder.LABELS)
        return ArabicText.join(chars, [m if m in valid else "" for m in marks])

    def clean(self, texts: list[str]) -> list[str]:
        normalized = (self.normalize(t) for t in texts)
        if self.tanween_on_alef is not None:
            normalized = (TanweenStyle.apply(t, self.tanween_on_alef) for t in normalized)
        kept = (t for t in normalized if ArabicText.marked_ratio(t) >= self.min_ratio)
        return list(dict.fromkeys(kept))  # حذف التكرار مع الحفاظ على الترتيب


@dataclass(frozen=True)
class Sample:
    """مقطع واحد جاهز للموديل."""

    input_ids: list[int]
    label_ids: list[int]


class DataPipeline:
    """نقطة الدخول الوحيدة اللي بيحتاجها باقي الفريق."""

    FILES = {"train": "train.csv", "val": "val.csv", "test": "test_inputs.csv"}

    def __init__(self, data_dir: str | Path = "data", cleaner: DataCleaner | None = None,
                 chunker: Chunker | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.cleaner = cleaner or DataCleaner()
        self.chunker = chunker or Chunker()
        self.encoder = Encoder()

    def load(self, split: str) -> pd.DataFrame:
        frame = pd.read_csv(self.data_dir / self.FILES[split], encoding="utf-8-sig")
        # الملفات ممكن تسمي العمود text أو diacritized / undiacritized
        source = "undiacritized" if split == "test" else "diacritized"
        if "text" not in frame.columns:
            frame = frame.rename(columns={source: "text"})
        missing = {"id", "text"} - set(frame.columns)
        if missing:
            raise ValueError(f"أعمدة ناقصة بملف {split}: {missing}")
        return frame.dropna(subset=["text"]) if split == "train" else frame

    def texts(self, split: str) -> list[str]:
        texts = self.load(split)["text"].astype(str).tolist()
        if split != "train":
            return texts
        if self.cleaner.tanween_on_alef is None:  # منمشي على طريقة val
            self.cleaner.tanween_on_alef = TanweenStyle.detect(self.texts("val"))
        return self.cleaner.clean(texts)

    def samples(self, texts: list[str]) -> list[Sample]:
        """للتدريب والتقييم: المقاطع اللي فيها شي نتعلمه."""
        result = []
        for text in texts:
            chars, marks = ArabicText.split(text)
            inputs = self.encoder.encode_chars(chars)
            labels = self.encoder.encode_labels(chars, marks)
            for s, e in self.chunker.spans(chars):
                if any(x != Encoder.IGNORE for x in labels[s:e]):
                    result.append(Sample(inputs[s:e], labels[s:e]))
        return result

    def inference_chunks(self, text: str) -> list[list[int]]:
        """للتوقع: كل المقاطع بالترتيب. لما تلزقوها بترجع الجملة كاملة."""
        chars = ArabicText.split(text)[0]
        ids = self.encoder.encode_chars(chars)
        return [ids[s:e] for s, e in self.chunker.spans(chars)]

    def label_distribution(self, samples: list[Sample]) -> Counter:
        return Counter(i for s in samples for i in s.label_ids if i != Encoder.IGNORE)