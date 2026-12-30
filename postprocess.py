"""الشخص 1: قاموس الكلمات وتصحيح توقعات الموديل فيه."""
from __future__ import annotations

from collections import Counter, defaultdict

from data import ArabicText


class WordDictionary:
    """لكل كلمة بدون تشكيل: كم مرة ظهرت كل طريقة تشكيل إلها."""

    def __init__(self) -> None:
        self._forms: dict[str, Counter] = defaultdict(Counter)

    @staticmethod
    def positions(chars: list[str]) -> list[list[int]]:
        """أماكن حروف كل كلمة (الترقيم والأرقام ما بتنحسب)."""
        words, current = [], []
        for i, c in enumerate([*chars, " "]):
            if c.isspace():
                if current:
                    words.append(current)
                current = []
            elif c in ArabicText.LETTERS:
                current.append(i)
        return words

    def fit(self, texts: list[str]) -> "WordDictionary":
        """تدرب من train فقط، مو من val."""
        self._forms.clear()
        for text in texts:
            chars, marks = ArabicText.split(text)
            for word in self.positions(chars):
                form = tuple(marks[i] for i in word)
                if any(form):
                    self._forms["".join(chars[i] for i in word)][form] += 1
        return self

    def best(self, word: str) -> tuple[tuple[str, ...], int, float] | None:
        """(أكثر تشكيل، عدد ظهور الكلمة، نسبة هالتشكيل) أو None."""
        forms = self._forms.get(word)
        if not forms:
            return None
        form, count = forms.most_common(1)[0]
        total = sum(forms.values())
        return form, total, count / total

    def __len__(self) -> int:
        return len(self._forms)


class DictionaryCorrector:
    """بيصحح توقع الموديل لما يكون القاموس واثق. حركة آخر حرف بتضل للموديل."""

    def __init__(self, dictionary: WordDictionary, min_count: int = 5,
                 min_ratio: float = 0.95, keep_case_ending: bool = True) -> None:
        self.dictionary = dictionary
        self.min_count = min_count
        self.min_ratio = min_ratio
        self.keep_case_ending = keep_case_ending

    def correct(self, prediction: str) -> str:
        chars, marks = ArabicText.split(prediction)
        for word in self.dictionary.positions(chars):
            found = self.dictionary.best("".join(chars[i] for i in word))
            if found is None:
                continue
            form, total, ratio = found
            if total < self.min_count or ratio < self.min_ratio:
                continue
            end = len(word) - 1 if self.keep_case_ending else len(word)
            for index, mark in zip(word[:end], form):
                marks[index] = mark
        return ArabicText.join(chars, marks)
