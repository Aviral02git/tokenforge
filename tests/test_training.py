import unittest
from pathlib import Path

from tokenforge import ByteLevelBPE
from tokenforge.trainer import train


ROOT = Path(__file__).resolve().parent.parent
CORPUS = (ROOT / "data" / "train.txt").read_text(encoding="utf-8")
SMALL_CORPUS = (
    "low lower lowest newer newest wider widest. "
    "the tokenizer learns merges from the text it is given. "
    "हिंदी में भी टोकन सीखे जाते हैं। "
) * 20


class TrainingTest(unittest.TestCase):
    def test_vocab_size_is_respected(self):
        for target in (300, 500, 800, 1200):
            with self.subTest(target=target):
                tokenizer = ByteLevelBPE.train(CORPUS, vocab_size=target)
                specials = len(tokenizer.special_tokens)
                self.assertEqual(tokenizer.vocab_size, target)
                self.assertEqual(tokenizer.num_merges, target - 256 - specials)

    def test_vocab_size_without_special_tokens(self):
        tokenizer = ByteLevelBPE.train(CORPUS, vocab_size=400, special_tokens=())
        self.assertEqual(tokenizer.num_merges, 400 - 256)
        self.assertEqual(tokenizer.special_tokens, {})

    def test_training_is_deterministic(self):
        first = ByteLevelBPE.train(CORPUS, vocab_size=400)
        second = ByteLevelBPE.train(CORPUS, vocab_size=400)
        self.assertEqual(first.to_dict()["merges"], second.to_dict()["merges"])
        self.assertEqual(first.encode(CORPUS[:400]), second.encode(CORPUS[:400]))

    def test_merges_actually_compress(self):
        model = train(SMALL_CORPUS, vocab_size=400)
        self.assertLess(model.tokens_after, model.tokens_before)
        self.assertGreater(model.tokens_before / model.tokens_after, 1.5)

    def test_training_stops_when_the_corpus_runs_out_of_pairs(self):
        tiny = "aa bb cc dd"
        model = train(tiny, vocab_size=4000, min_pair_count=1)
        self.assertLess(model.vocab_size, 4000)
        self.assertGreater(model.vocab_size, 256)

    def test_min_pair_count_stops_rare_merges(self):
        permissive = train(CORPUS, vocab_size=1500, min_pair_count=1)
        strict = train(CORPUS, vocab_size=1500, min_pair_count=20)
        self.assertLessEqual(strict.vocab_size, permissive.vocab_size)

    def test_rejects_a_vocab_smaller_than_the_bytes(self):
        with self.assertRaises(ValueError):
            train(CORPUS, vocab_size=100)


if __name__ == "__main__":
    unittest.main()
