"""الشخص 1: نموذج بسيط للمقارنة. كل كلمة بتاخد أكثر تشكيل إلها بالتدريب."""
from __future__ import annotations

from postprocess import DictionaryCorrector, WordDictionary


class WordBaseline:
    def __init__(self) -> None:
        self.dictionary = WordDictionary()

    def fit(self, texts: list[str]) -> "WordBaseline":
        self.dictionary.fit(texts)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        """الكلمة غير المعروفة بتضل بدون تشكيل."""
        filler = DictionaryCorrector(self.dictionary, min_count=1, min_ratio=0.0,
                                     keep_case_ending=False)
        return [filler.correct(t) for t in texts]
