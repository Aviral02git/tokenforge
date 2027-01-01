"""The Hugging Face export must produce exactly tokenforge's ids."""

import json
import tempfile
import unittest
from pathlib import Path

from tokenforge import Tokenizer

ROOT = Path(__file__).resolve().parent.parent

try:
    from tokenizers import Tokenizer as HFTokenizer

    HAVE_HF = hasattr(HFTokenizer, "encode")
except ImportError:  # pragma: no cover
    HAVE_HF = False


class ExportFilesTest(unittest.TestCase):
    def test_files_are_written_and_are_json(self):
        tok = Tokenizer.from_pretrained()
        with tempfile.TemporaryDirectory() as tmp:
            out = tok.to_huggingface(tmp)
            payload = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
            config = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["model"]["type"], "BPE")
        self.assertEqual(len(payload["model"]["merges"]), tok.num_merges)
        self.assertEqual(
            len(payload["model"]["vocab"]) + len(payload["added_tokens"]), tok.vocab_size
        )
        self.assertEqual(config["eos_token"], "<|endoftext|>")
        self.assertIn("chat_template", config)


@unittest.skipUnless(HAVE_HF, "needs `pip install 'tokenizers<1'`")
class ParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.from_pretrained()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tok.to_huggingface(cls.tmp.name)
        cls.hf = HFTokenizer.from_file(str(Path(cls.tmp.name) / "tokenizer.json"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_identical_ids_on_every_held_out_slice(self):
        for path in sorted((ROOT / "data" / "eval").glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            with self.subTest(slice=path.stem):
                ours = self.tok.encode(text)
                theirs = self.hf.encode(text, add_special_tokens=False).ids
                self.assertEqual(ours, theirs)
                self.assertEqual(self.hf.decode(theirs), text)

    def test_identical_ids_with_special_tokens(self):
        text = "<|im_start|>user\nनमस्ते<|im_end|>\n"
        self.assertEqual(
            self.tok.encode(text, allowed_special="all"),
            self.hf.encode(text, add_special_tokens=False).ids,
        )

    def test_nfd_input_is_normalised_the_same_way(self):
        text = "क़िला café"
        import unicodedata

        nfd = unicodedata.normalize("NFD", text)
        self.assertEqual(self.tok.encode(nfd), self.hf.encode(nfd, add_special_tokens=False).ids)


if __name__ == "__main__":
    unittest.main()
