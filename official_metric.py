"""حساب المقاييس الخمسة كما في دفتر التقييم الرسمي للمسابقة (منقول منه).

المصدر: https://www.kaggle.com/code/zeinadallal/notebook12ce1827ca
"""
from __future__ import annotations

import re
import unicodedata

SHADDA = "\u0651"
TATWEEL = "\u0640"
_LETTERS = r"\u0621-\u063A\u0641-\u064A\u0671-\u06D3\u06D5"
_MARKS = r"\u064B-\u0652\u0670"
_UNIT_RE = re.compile(rf"([{_LETTERS}])([{_MARKS}]*)")
_WORD_RE = re.compile(rf"(?:[{_LETTERS}][{_MARKS}]*)+")
_ALEF_LIKE = {"\u0627", "\u0622", "\u0671", "\u0649"}

Word = list[tuple[str, str]]


def _canonical_marks(marks: str) -> str:
    unique = set(marks)
    rest = "".join(sorted(unique - {SHADDA}))
    return (SHADDA if SHADDA in unique else "") + rest


def parse_words(text: str) -> list[Word]:
    text = unicodedata.normalize("NFC", text).replace(TATWEEL, "")
    return [[(base, _canonical_marks(marks)) for base, marks in _UNIT_RE.findall(m.group(0))]
            for m in _WORD_RE.finditer(text)]


def _is_conventionally_unmarked(word: Word, i: int) -> bool:
    """حروف بتنكتب عادة بلا حركة: الألف، وواو ويا المد."""
    base, marks = word[i]
    if marks:
        return False
    if base in _ALEF_LIKE:
        return True
    if i > 0:
        previous = word[i - 1][1]
        if base == "\u0648" and "\u064F" in previous:
            return True
        if base == "\u064A" and "\u0650" in previous:
            return True
    return False


def evaluate(references: list[str], predictions: list[str]) -> dict[str, float]:
    if len(references) != len(predictions):
        raise ValueError("عدد التوقعات لازم يساوي عدد المراجع")
    words = letters = nfd = 0
    der_total = der_morph = wer_total = wer_morph = 0
    for reference, prediction in zip(references, predictions):
        truth_words = parse_words(reference)
        guess_words = parse_words(prediction)
        if len(truth_words) != len(guess_words):
            guess_words = [None] * len(truth_words)  # الجملة كلها غلط
        for truth, guess in zip(truth_words, guess_words):
            if guess is None or [b for b, _ in guess] != [b for b, _ in truth]:
                guess = [(base, "") for base, _ in truth]
            errors = [g[1] != t[1] for t, g in zip(truth, guess)]
            words += 1
            letters += len(truth)
            der_total += sum(errors)
            der_morph += sum(errors[:-1])
            wer_total += any(errors)
            wer_morph += any(errors[:-1])
            nfd += any(not marks and not _is_conventionally_unmarked(truth, i)
                       for i, (_, marks) in enumerate(truth))
    if not words:
        raise ValueError("ما في كلمات عربية بالمرجع")
    return {
        "total_der": 100 * der_total / letters,
        "morph_der": 100 * der_morph / letters,
        "total_wer": 100 * wer_total / words,
        "morph_wer": 100 * wer_morph / words,
        "nfd_rate": 100 * nfd / words,
    }
