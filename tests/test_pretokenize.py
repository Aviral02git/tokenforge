import unittest

from tokenforge.pretokenize import pretokenize


SAMPLES = [
    "",
    "   ",
    "hello world",
    "a  b",
    "नमस्ते दुनिया",
    "कि किताबें पढ़ना अच्छा है",
    "yaar ye kaam ho gya kya? 😂😂",
    "x = [i**2 for i in range(10)]\n# comment\n",
    "def f(a, b):\n\treturn a + b\n\n\n",
    "I'll won't can't",
    "₹399, 2026-12-30, 1,824 passes",
]


class PreTokenizeTest(unittest.TestCase):
    def test_pieces_rebuild_the_original_text(self):
        for text in SAMPLES:
            with self.subTest(text=text):
                self.assertEqual("".join(pretokenize(text)), text)

    def test_no_empty_pieces(self):
        for text in SAMPLES:
            with self.subTest(text=text):
                self.assertTrue(all(piece for piece in pretokenize(text)))

    def test_devanagari_cluster_stays_together(self):
        # क + ि must be one piece, otherwise no merge can ever join them.
        self.assertEqual(pretokenize("कि"), ["कि"])
        self.assertIn(" पढ़ना", pretokenize(" पढ़ना"))

    def test_leading_space_glues_to_the_word(self):
        self.assertEqual(pretokenize("hello world"), ["hello", " world"])
        self.assertEqual(pretokenize("a  b"), ["a", " ", " b"])

    def test_newline_is_not_the_optional_space(self):
        pieces = pretokenize("a\nb")
        self.assertEqual(pieces, ["a", "\n", "b"])

    def test_contractions_split_off(self):
        self.assertEqual(pretokenize("I'll"), ["I", "'ll"])

    def test_emoji_are_one_symbol_run(self):
        self.assertEqual(pretokenize("ok 😂😂"), ["ok", " 😂😂"])


if __name__ == "__main__":
    unittest.main()
