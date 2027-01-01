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

    def test_zero_width_joiners_stay_inside_the_word(self):
        # Marathi eyelash ra and Bengali ya-phala use ZWJ; Telugu and Tamil
        # use ZWNJ. Cutting at them breaks every such word in three.
        self.assertEqual(pretokenize("क्\u200dष"), ["क्\u200dष"])
        self.assertEqual(pretokenize("र\u200d्या"), ["र\u200d्या"])
        self.assertEqual(pretokenize(" ఇన్\u200cఫో"), [" ఇన్\u200cఫో"])

    def test_emoji_zwj_sequence_is_one_symbol_run(self):
        self.assertEqual(pretokenize("👨\u200d👩\u200d👧"), ["👨\u200d👩\u200d👧"])

    def test_digits_come_in_groups_of_three(self):
        self.assertEqual(pretokenize("12345678"), ["123", "456", "78"])
        self.assertEqual(pretokenize("in 2026"), ["in", " 202", "6"])
        self.assertEqual(pretokenize("१२३४"), ["१२३", "४"])

    def test_information_separators_are_not_whitespace(self):
        # str.isspace() says yes, Unicode White_Space and regex \s say no.
        self.assertEqual(pretokenize("a\x1cb"), ["a", "\x1c", "b"])


class SplitPatternParityTest(unittest.TestCase):
    """The regex used by the Hugging Face export must split identically."""

    def test_regex_matches_the_hand_written_splitter(self):
        try:
            import regex
        except ImportError:
            self.skipTest("pip install regex")
        from pathlib import Path

        from tokenforge.pretokenize import SPLIT_PATTERN

        pattern = regex.compile(SPLIT_PATTERN)
        root = Path(__file__).resolve().parent.parent
        texts = SAMPLES + [
            "a\n b",
            "a\n\nb",
            "x \t y",
            "trail\t ",
            "I'll 'S",
            "\u200dx",
            "a\u3000b",
            "a\x85b",
            "a\u2028b",
            "\u0301x",
            "12345678 3.14",
        ]
        texts += [p.read_text(encoding="utf-8") for p in sorted((root / "data" / "eval").glob("*.txt"))]
        for text in texts:
            with self.subTest(text=text[:40]):
                self.assertEqual(pattern.findall(text), pretokenize(text))


if __name__ == "__main__":
    unittest.main()
