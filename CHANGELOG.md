# Changelog

## 0.3.0

Breaking: model files are format version 2, and the released model was
retrained. Version 1 files still load.

- **Pre-tokeniser.** Zero-width joiner and non-joiner stay inside the word
  (they select conjunct shapes in Marathi, Bengali and Telugu); digits split
  into groups of at most three; whitespace follows Unicode White_Space exactly;
  contractions match ASCII letters only. The rule is also published as one
  regular expression, `SPLIT_PATTERN`, tested to give identical pieces.
- **NFC normalisation** before training and encoding.
- **Special tokens** `<|endoftext|>`, `<|pad|>`, `<|im_start|>`, `<|im_end|>`
  at the end of the vocabulary, off by default in `encode` so user text can
  never inject one (`allowed_special=` to enable), plus `add_bos`/`add_eos`.
- **Pipeline API:** `encode_batch`, `tok(texts, padding=, truncation=,
  max_length=)` returning `input_ids` and `attention_mask`, `pad`,
  `apply_chat_template` (ChatML), `decode(skip_special_tokens=)`.
- **Rust core** (PyO3 + rayon), built automatically when a Rust toolchain is
  present, same ids as the Python reference; about 13x faster single-threaded.
- **Hugging Face export:** `to_huggingface()` / `tokenforge export-hf` writes
  `tokenizer.json` that `AutoTokenizer` loads, with identical ids.
- **Evaluation:** FLORES-200 devtest (out-of-domain), tokenization premium
  against English, seven untrained Indian languages, NFC effect, GPT-4o
  baseline, same-corpus GPT-2 BPE and SentencePiece unigram baselines.
- **Downstream experiment:** the same small GPT trained with three tokenizers
  at equal compute, scored in bits per byte.
- **Browser playground** (`docs/index.html`) with a JavaScript encoder checked
  id-for-id against Python, a Gradio Space demo, a Hub upload script.
- CI on Linux, macOS and Windows, Python 3.10 to 3.14, with and without the Rust
  core; ruff, mypy, clippy; property-based tests with Hypothesis; release
  workflow building abi3 wheels.

## 0.2.0

32,768-token model trained on 24.7 MB across seven slices, bucket-queue
trainer, `Tokenizer.from_pretrained()`, evaluation against five tokenizers.

## 0.1.0

Byte-level BPE from scratch: pre-tokeniser, trainer, encode, decode, CLI.
