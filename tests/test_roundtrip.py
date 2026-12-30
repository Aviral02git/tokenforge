import unittest

from tokenforge import ByteLevelBPE


CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "she sells sea shells by the sea shore. "
    "नमस्ते दुनिया। यह एक छोटा सा परीक्षण है। "
    "yaar ye kaam ho gya kya, kal milte hain. "
    "def add(a, b):\n    return a + b\n"
) * 5

TEXTS = [
    "hello world",
    "",
    " ",
    "\n\n",
    "नमस्ते दुनिया, आप कैसे हैं?",
    "कि किताबें पढ़ना अच्छा है",
    "yaar ye kaam ho gya kya? 😂😂",
    "mixed हिंदी and English in one line",
    "def add(a, b):\n\treturn a + b  # टिप्पणी\n",
    "emoji 👨‍👩‍👧‍👦 family, flags 🇮🇳, maths ∑∞≠",
    "trailing whitespace   ",
    "  leading whitespace",
    "a" * 500,
    "₹399 | 2026-12-30 | 22:05 IST",
    "\u200bzero width space and \u00a0nbsp",
]


class RoundTripTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = ByteLevelBPE.train(CORPUS, vocab_size=600)

    def test_decode_encode_is_identity(self):
        for text in TEXTS:
            with self.subTest(text=text[:40]):
                ids = self.tokenizer.encode(text)
                self.assertEqual(self.tokenizer.decode(ids), text)

    def test_ids_are_inside_the_vocabulary(self):
        for text in TEXTS:
            for token_id in self.tokenizer.encode(text):
                self.assertGreaterEqual(token_id, 0)
                self.assertLess(token_id, self.tokenizer.vocab_size)

    def test_arbitrary_bytes_decode_without_raising(self):
        # Ids that never came from real text must not crash the decoder.
        junk = list(range(256))
        self.assertIsInstance(self.tokenizer.decode(junk), str)

    def test_long_repeated_text_round_trips(self):
        text = ("नमस्ते दुनिया " * 200) + ("hello world " * 200)
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)


if __name__ == "__main__":
    unittest.main()
