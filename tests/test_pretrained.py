import tempfile
import unittest
from pathlib import Path

from tokenforge import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
SLICES = ["en", "hi", "bn", "ta", "te", "mr", "hinglish"]
SAMPLE = (
    "yaar ye kaam ho gya kya? नमस्ते दुनिया, आप कैसे हैं? "
    "তুমি কেমন আছো? நல்வரவு, எப்படி இருக்கிறீர்கள்? "
    "మీరు ఎలా ఉన్నారు? तू कसा आहेस? 😀 2026 ₹399"
)


class PretrainedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer.from_pretrained()

    def test_bundled_model_loads_without_a_download(self):
        self.assertEqual(self.tokenizer.vocab_size, 32768)
        self.assertGreater(self.tokenizer.num_merges, 0)

    def test_round_trip_on_a_line_of_every_script(self):
        ids = self.tokenizer.encode(SAMPLE)
        self.assertTrue(ids)
        self.assertEqual(self.tokenizer.decode(ids), SAMPLE)

    def test_round_trip_on_held_out_text_from_every_slice(self):
        for code in SLICES:
            path = ROOT / "data" / "eval" / f"{code}.txt"
            if not path.exists():
                self.skipTest(f"{path} is missing")
            text = path.read_text(encoding="utf-8")[:4000]
            with self.subTest(slice=code):
                self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_known_names_and_paths_both_work(self):
        from_path = Tokenizer.from_pretrained(ROOT / "tokenforge" / "data" / "tokenforge-32k.json")
        self.assertEqual(from_path.encode(SAMPLE), self.tokenizer.encode(SAMPLE))

    def test_indian_text_is_cheaper_than_bytes(self):
        for text in ("नमस्ते दुनिया", "তুমি কেমন আছো", "வணக்கம்", "నమస్కారం", "नमस्कार"):
            with self.subTest(text=text):
                ids = self.tokenizer.encode(text)
                self.assertLess(len(ids), len(text.encode("utf-8")))


class TrainFromFilesTest(unittest.TestCase):
    def test_training_on_several_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.txt"
            second = Path(tmp) / "b.txt"
            first.write_text("नमस्ते दुनिया। यह एक परीक्षण है।\n" * 40, encoding="utf-8")
            second.write_text("hello world, this is a test of the tokenizer.\n" * 40, encoding="utf-8")
            tokenizer = Tokenizer.from_files([first, second], vocab_size=400)
        # The corpus is tiny, so training stops when it runs out of pairs.
        self.assertGreater(tokenizer.vocab_size, 300)
        self.assertLessEqual(tokenizer.vocab_size, 400)
        text = "नमस्ते world"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)


if __name__ == "__main__":
    unittest.main()
