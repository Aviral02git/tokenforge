"""The optional Rust core must agree with the Python reference, id for id."""

import random
import unicodedata
import unittest
from pathlib import Path

from tokenforge import Tokenizer
from tokenforge.pretokenize import pretokenize
from tokenforge.tokenizer import HAVE_RUST

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(HAVE_RUST, "Rust core not built (pip install with a Rust toolchain)")
class RustParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenforge import _core

        cls.core = _core
        cls.rust = Tokenizer.from_pretrained()
        cls.python = Tokenizer.from_pretrained()
        cls.python.use_rust = False

    def slices(self):
        return [p.read_text(encoding="utf-8") for p in sorted((ROOT / "data" / "eval").glob("*.txt"))]

    def test_pretokenize_matches_on_held_out_text(self):
        for text in self.slices():
            self.assertEqual(self.core.pretokenize(text), pretokenize(text))

    def test_pretokenize_matches_on_random_assigned_characters(self):
        # Characters new in a later Unicode version than Python's may be
        # classified differently by the Rust tables, so only characters
        # Python knows are drawn. Both paths stay lossless either way.
        rng = random.Random(0)
        codepoints = list(range(0x20, 0x3000)) + list(range(0x1F300, 0x1F700))
        pool = [
            chr(c) for c in codepoints if unicodedata.category(chr(c)) not in ("Cs", "Cn")
        ] + list("\u200c\u200d\x1c\x85 \n\t'sSlLdD0123")
        for _ in range(20000):
            text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 15)))
            self.assertEqual(self.core.pretokenize(text), pretokenize(text), repr(text))

    def test_ids_match_on_held_out_text(self):
        for text in self.slices():
            self.assertEqual(self.rust.encode(text), self.python.encode(text))

    def test_batch_matches(self):
        texts = [t[:3000] for t in self.slices()]
        self.assertEqual(self.rust.encode_batch(texts), [self.python.encode(t) for t in texts])


if __name__ == "__main__":
    unittest.main()
