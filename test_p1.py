"""فحوصات شغل الشخص 1:  python -m unittest test_p1 -v"""
import unittest

from baseline import WordBaseline
from data import ArabicText, Chunker, DataCleaner, DataPipeline, Encoder, TanweenStyle
from postprocess import DictionaryCorrector, WordDictionary

TEXT = "كَتَبَ الطَّالِبُ الدَّرْسَ ، 12 ."


class TestPerson1(unittest.TestCase):
    def test_split_join(self):
        self.assertEqual(ArabicText.split(ArabicText.join(*ArabicText.split(TEXT))),
                         ArabicText.split(TEXT))

    def test_labels(self):
        self.assertEqual(len(Encoder.LABELS), 15)
        self.assertEqual(len(set(Encoder.LABELS)), 15)

    def test_encode_decode(self):
        encoder = Encoder()
        chars, marks = ArabicText.split(TEXT)
        ids = [max(i, 0) for i in encoder.encode_labels(chars, marks)]
        self.assertEqual(encoder.decode(ArabicText.strip(TEXT), ids),
                         ArabicText.join(chars, marks))

    def test_chunks_lose_nothing(self):
        chars = list(ArabicText.strip(TEXT) * 40)
        spans = Chunker(50).spans(chars)
        self.assertEqual([c for s, e in spans for c in chars[s:e]], chars)
        self.assertTrue(all(e - s <= 50 for s, e in spans))

    def test_word_longer_than_chunk(self):
        self.assertEqual(Chunker(4).spans(list("ا" * 10)), [(0, 4), (4, 8), (8, 10)])

    def test_cleaner(self):
        kept = DataCleaner(0.5).clean([TEXT, TEXT, ArabicText.strip(TEXT)])
        self.assertEqual(len(kept), 1)

    def test_tanween(self):
        before, on = "كتابًا", "كتاباً"
        self.assertEqual(ArabicText.split(TanweenStyle.apply(before, True)), ArabicText.split(on))
        self.assertEqual(ArabicText.split(TanweenStyle.apply(on, False)), ArabicText.split(before))
        self.assertTrue(TanweenStyle.detect([on]))

    def test_samples(self):
        for sample in DataPipeline().samples([TEXT]):
            self.assertEqual(len(sample.input_ids), len(sample.label_ids))

    def test_baseline(self):
        model = WordBaseline().fit([TEXT])
        self.assertEqual(model.predict([ArabicText.strip(TEXT)])[0], DataCleaner.normalize(TEXT))

    def test_corrector_keeps_last_letter(self):
        corrector = DictionaryCorrector(WordDictionary().fit(["كَتَبَ"]), min_count=1)
        self.assertEqual(ArabicText.split(corrector.correct("كُتُبُ"))[1],
                         ["\u064E", "\u064E", "\u064F"])


if __name__ == "__main__":
    unittest.main()
