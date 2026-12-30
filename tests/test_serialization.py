import json
import tempfile
import unittest
from pathlib import Path

from tokenforge import ByteLevelBPE


CORPUS = (
    "the tokenizer saves its merge table as json. "
    "नमस्ते दुनिया। यह पाठ सहेजा जाता है। "
    "yaar ye file save ho gayi kya? "
) * 10

TEXTS = ["hello world", "नमस्ते दुनिया", "yaar ye kaam ho gya", "def f(): return 1"]


class SerializationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = ByteLevelBPE.train(CORPUS, vocab_size=500)

    def test_save_and_load_reproduce_identical_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "merges.json"
            self.tokenizer.save(path)
            reloaded = ByteLevelBPE.load(path)
        self.assertEqual(reloaded.vocab_size, self.tokenizer.vocab_size)
        for text in TEXTS:
            with self.subTest(text=text):
                self.assertEqual(reloaded.encode(text), self.tokenizer.encode(text))
                self.assertEqual(reloaded.decode(reloaded.encode(text)), text)

    def test_file_is_readable_json_with_a_format_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "merges.json"
            self.tokenizer.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["format"], "byte-level-bpe")
        self.assertEqual(payload["vocab_size"], self.tokenizer.vocab_size)
        self.assertEqual(len(payload["merges"]), self.tokenizer.num_merges)
        self.assertTrue(all(isinstance(pair, list) and len(pair) == 2 for pair in payload["merges"]))

    def test_save_creates_missing_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "models" / "nested" / "merges.json"
            self.tokenizer.save(path)
            self.assertTrue(path.exists())

    def test_load_rejects_another_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.json"
            path.write_text(json.dumps({"format": "something-else", "merges": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ByteLevelBPE.load(path)


if __name__ == "__main__":
    unittest.main()
