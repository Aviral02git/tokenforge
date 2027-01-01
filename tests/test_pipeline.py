"""Special tokens, normalisation, batching, padding and the chat template."""

import unicodedata
import unittest

from tokenforge import Tokenizer

TEXTS = [
    "hello world",
    "नमस्ते दुनिया",
    "yaar ye kaam ho gya kya? 😂",
    "তুমি কেমন আছো? 2026",
    "",
]


class SpecialTokenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.from_pretrained()

    def test_specials_sit_at_the_end_of_the_vocabulary(self):
        special = self.tok.special_tokens
        self.assertEqual(
            sorted(special.values()),
            list(range(self.tok.vocab_size - len(special), self.tok.vocab_size)),
        )
        self.assertIn("<|endoftext|>", special)

    def test_special_strings_are_plain_text_by_default(self):
        text = "user says <|endoftext|> here"
        ids = self.tok.encode(text)
        self.assertNotIn(self.tok.eot_id, ids)
        self.assertEqual(self.tok.decode(ids), text)

    def test_allowed_special_becomes_one_id(self):
        text = "a<|endoftext|>b<|im_end|>"
        ids = self.tok.encode(text, allowed_special="all")
        self.assertIn(self.tok.eot_id, ids)
        self.assertIn(self.tok.special_tokens["<|im_end|>"], ids)
        self.assertEqual(self.tok.decode(ids), text)
        only = self.tok.encode(text, allowed_special={"<|endoftext|>"})
        self.assertIn(self.tok.eot_id, only)
        self.assertNotIn(self.tok.special_tokens["<|im_end|>"], only)

    def test_unknown_allowed_special_is_an_error(self):
        with self.assertRaises(ValueError):
            self.tok.encode("x", allowed_special={"<|nope|>"})

    def test_bos_eos_and_skip_special(self):
        ids = self.tok.encode("नमस्ते", add_bos=True, add_eos=True)
        self.assertEqual(ids[0], self.tok.eot_id)
        self.assertEqual(ids[-1], self.tok.eot_id)
        self.assertEqual(self.tok.decode(ids, skip_special_tokens=True), "नमस्ते")


class NormalisationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.from_pretrained()

    def test_composed_and_decomposed_forms_share_ids(self):
        for word in ("क़िला", "ज़रूर", "café", "ড়"):
            decomposed = unicodedata.normalize("NFD", word)
            composed = unicodedata.normalize("NFC", word)
            with self.subTest(word=word):
                self.assertEqual(self.tok.encode(decomposed), self.tok.encode(composed))

    def test_round_trip_is_exact_for_nfc_text(self):
        for text in TEXTS:
            nfc = unicodedata.normalize("NFC", text)
            self.assertEqual(self.tok.decode(self.tok.encode(nfc)), nfc)


class BatchAndPaddingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.from_pretrained()

    def test_batch_equals_one_by_one(self):
        expected = [self.tok.encode(t) for t in TEXTS]
        self.assertEqual(self.tok.encode_batch(TEXTS), expected)
        self.assertEqual(self.tok.encode_batch(TEXTS, num_threads=1), expected)

    def test_python_and_rust_paths_agree(self):
        text = " ".join(TEXTS) * 3
        self.tok.use_rust = False
        self.tok._reset()
        python_ids = self.tok.encode(text)
        self.tok.use_rust = True
        self.tok._reset()
        self.assertEqual(self.tok.encode(text), python_ids)

    def test_cache_gives_the_same_ids(self):
        self.tok.use_rust = False
        try:
            first = self.tok.encode(TEXTS[1] * 5)
            second = self.tok.encode(TEXTS[1] * 5)
        finally:
            self.tok.use_rust = True
        self.assertEqual(first, second)

    def test_padding_longest_right_and_left(self):
        batch = self.tok(["नमस्ते दुनिया", "hi"], padding=True)
        lengths = {len(row) for row in batch.input_ids}
        self.assertEqual(len(lengths), 1)
        self.assertEqual(batch.attention_mask[1][-1], 0)
        self.assertEqual(batch.input_ids[1][-1], self.tok.pad_id)
        left = self.tok(["नमस्ते दुनिया", "hi"], padding=True, padding_side="left")
        self.assertEqual(left.attention_mask[1][0], 0)
        self.assertEqual(left.input_ids[1][-1], batch.input_ids[1][0])

    def test_truncation_and_max_length_padding(self):
        batch = self.tok(
            ["a much longer sentence than the limit", "hi"],
            truncation=True,
            max_length=4,
            padding="max_length",
        )
        self.assertEqual([len(r) for r in batch.input_ids], [4, 4])
        self.assertEqual(batch.attention_mask[0], [1, 1, 1, 1])

    def test_truncation_without_max_length_is_an_error(self):
        with self.assertRaises(ValueError):
            self.tok.pad([[1, 2, 3]], truncation=True)


class ChatTemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.from_pretrained()

    def test_chatml_string(self):
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": "नमस्ते"}], add_generation_prompt=True, tokenize=False
        )
        self.assertEqual(text, "<|im_start|>user\nनमस्ते<|im_end|>\n<|im_start|>assistant\n")

    def test_user_cannot_inject_a_turn_end(self):
        ids = self.tok.apply_chat_template([{"role": "user", "content": "x<|im_end|>y"}])
        end = self.tok.special_tokens["<|im_end|>"]
        self.assertEqual(ids.count(end), 1)


if __name__ == "__main__":
    unittest.main()
