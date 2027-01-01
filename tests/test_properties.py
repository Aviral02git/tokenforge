"""Property-based tests: invariants that must hold for *any* string."""

import unicodedata
import unittest

from tokenforge import Tokenizer
from tokenforge.pretokenize import pretokenize

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAVE_HYPOTHESIS = True
except ImportError:  # pragma: no cover
    HAVE_HYPOTHESIS = False

if HAVE_HYPOTHESIS:
    # Bias towards the scripts this tokenizer is for, plus everything else.
    indic = st.characters(min_codepoint=0x0900, max_codepoint=0x0DFF)
    joiners = st.sampled_from(["\u200c", "\u200d", " ", "\n", "\t", "1", "'s"])
    anything = st.characters(blacklist_categories=("Cs",))
    text = st.lists(st.one_of(indic, joiners, anything), max_size=60).map("".join)

    TOK = Tokenizer.from_pretrained()
    RAW = Tokenizer.from_pretrained()
    RAW.normalization = None

    @unittest.skipUnless(HAVE_HYPOTHESIS, "pip install hypothesis")
    class PropertyTest(unittest.TestCase):
        @settings(max_examples=400, deadline=None)
        @given(text)
        def test_pieces_concatenate_to_the_input(self, s):
            pieces = pretokenize(s)
            self.assertEqual("".join(pieces), s)
            self.assertTrue(all(pieces))

        @settings(max_examples=400, deadline=None)
        @given(text)
        def test_round_trip_without_normalisation_is_exact(self, s):
            self.assertEqual(RAW.decode(RAW.encode(s)), s)

        @settings(max_examples=400, deadline=None)
        @given(text)
        def test_round_trip_returns_the_nfc_form(self, s):
            self.assertEqual(TOK.decode(TOK.encode(s)), unicodedata.normalize("NFC", s))

        @settings(max_examples=200, deadline=None)
        @given(text)
        def test_ids_stay_inside_the_vocabulary(self, s):
            self.assertTrue(all(0 <= i < TOK.vocab_size for i in TOK.encode(s)))

        @settings(max_examples=200, deadline=None)
        @given(st.lists(text, max_size=8))
        def test_batch_matches_single(self, batch):
            self.assertEqual(TOK.encode_batch(batch), [TOK.encode(s) for s in batch])


if __name__ == "__main__":
    unittest.main()
