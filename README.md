# tokenforge

[![CI](https://github.com/Aviral02git/tokenforge/actions/workflows/ci.yml/badge.svg)](https://github.com/Aviral02git/tokenforge/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-aviwork%2Ftokenforge--32k-yellow)](https://huggingface.co/aviwork/tokenforge-32k)

A tokenizer for Indian languages, built from scratch: byte-level BPE with an Indic-aware pre-tokeniser, a Rust core as fast as OpenAI's `tiktoken`, and a Hugging Face export that gives identical ids.

On professionally translated text it has never seen (FLORES-200), the same sentence costs **1.33x to 1.65x the English token count** in Hindi, Bengali, Tamil, Telugu and Marathi. GPT-4o's tokenizer pays 1.57x to 1.98x with six times the vocabulary; GPT-4's pays 4.8x to 8.3x. And a small GPT trained with tokenforge reaches **10% lower bits per byte (16% on Hindi)** than the same model trained with GPT-2-style BPE on the same data at the same compute.

**[Try the playground](https://aviral02git.github.io/tokenforge/)** | [Technical report](docs/REPORT.md) | [Full evaluation](results/eval_report.md) | [Tokenizer on Hugging Face](https://huggingface.co/aviwork/tokenforge-32k)

Install:

```bash
pip install git+https://github.com/Aviral02git/tokenforge
```

```python
from tokenforge import Tokenizer

tok = Tokenizer.from_pretrained()  # bundled 32,768-token model, no download
ids = tok.encode("yaar ye kaam ho gya, नमस्ते दुनिया")
tok.decode(ids)  # 'yaar ye kaam ho gya, नमस्ते दुनिया'

batch = tok(["नमस्ते", "hello world"], padding=True, truncation=True, max_length=128)
batch["input_ids"], batch["attention_mask"]

tok.apply_chat_template([{"role": "user", "content": "नमस्ते"}], add_generation_prompt=True)
```

With Hugging Face `transformers`:

```python
tok.to_huggingface("tokenforge-32k/")  # or: tokenforge export-hf --out tokenforge-32k/
from transformers import AutoTokenizer

hf = AutoTokenizer.from_pretrained("tokenforge-32k/")  # same ids as tokenforge, checked in CI
```

## Results

### 1. What a speaker of each language pays for the same meaning

FLORES-200 devtest: 1,012 sentences from WikiNews, WikiJunior and WikiVoyage, translated by professionals from the same English originals. None of it is in the training data, and its register differs from the Wikipedia articles tokenforge was trained on. The *tokenization premium* is tokens for the language divided by tokens for the same sentences in English, under the same tokenizer. 1.00x is parity.

| language | tokenforge (32,768) | GPT-4o, o200k (200,019) | GPT-4, cl100k (100,277) |
| --- | ---: | ---: | ---: |
| Hindi | **1.35x** | 1.57x | 4.77x |
| Bengali | **1.37x** | 1.70x | 5.83x |
| Tamil | **1.42x** | 1.98x | 7.64x |
| Telugu | **1.65x** | 1.93x | 8.29x |
| Marathi | **1.33x** | 1.82x | 5.05x |

In bytes per token on the same text, tokenforge ties GPT-4o on Hindi (7.96 against 7.99) and Telugu (6.84 against 6.84) and is ahead on Bengali, Tamil and Marathi. GPT-4o stays ahead on English (4.95 against 4.23): a 32k vocabulary shared by seven slices cannot match a 200k one on English.

### 2. Does it make a language model better?

A tokenizer is only worth something if the model trained on it is better. The same GPT was trained from scratch three times, once per tokenizer, all three trained on the **same 24.7 MB corpus at the same 32,768-token vocabulary**, so only the algorithm differs. Scores are bits per byte on held-out text: lower is better, and it is comparable across tokenizers because it divides by bytes, not tokens.

| slice | tokenforge | GPT-2 BPE, same corpus | SentencePiece unigram, same corpus |
| --- | ---: | ---: | ---: |
| English | **2.266** | 2.274 | 2.309 |
| Hindi | **1.260** | 1.507 | 1.286 |
| Bengali | 1.234 | 1.484 | **1.210** |
| Tamil | **1.207** | 1.400 | 1.211 |
| Telugu | **1.371** | 1.592 | 1.375 |
| Marathi | **1.223** | 1.491 | 1.234 |
| Hinglish | **2.518** | 2.580 | 2.528 |
| **mean** | 1.583 | 1.761 | 1.593 |

Against GPT-2-style BPE, the recipe behind GPT-2 and RoBERTa, tokenforge gives **10% lower bits per byte on average and 16% lower on Hindi**, and is better on all seven slices, English included. Part of the gain is that each training step carries more text (5.67 bytes per token against 3.89, so 17.4 MB of text seen against 12.0 MB at equal compute): that is exactly what a better tokenizer buys. Against SentencePiece unigram, the recipe behind T5, mT5 and Gemma, the two are level: tokenforge is ahead on six slices and behind on Bengali, and a 0.6% difference in the mean is within what a second seed could move. The model is small (8.1M parameters, 1,500 steps on CPU, one seed); full setup in [`results/lm_experiment.md`](results/lm_experiment.md).

### 3. Speed

Every engine below runs the *same* tokenforge-32k vocabulary and produces identical ids (checked before timing), so this compares implementations, not vocabularies.

| engine | mode | MB/s | identical ids |
| --- | --- | ---: | :---: |
| tokenforge (Python) | cold cache | 0.93 | yes |
| tokenforge (Python) | warm cache | 3.59 | yes |
| tokenforge (Rust) | one by one | 25.99 | yes |
| tokenforge (Rust) | batch, 2 threads | 23.00 | yes |
| tiktoken (same vocab) | one by one | 11.98 | yes |
| tiktoken (same vocab) | batch, 2 threads | 9.75 | yes |
| HF tokenizers (same vocab) | one by one | 2.92 | yes |
| HF tokenizers (same vocab) | batch, 2 threads | 4.19 | yes |

On this 2-core machine the Rust core encodes about twice as fast as `tiktoken` on the same vocabulary and nearly 30 times faster than pure Python on a cold cache; batching barely helps with two cores, because turning results into Python lists is serial. Numbers vary by about 20% between runs on a shared machine; `results/benchmark.md` has the latest run.

### 4. In-domain compression against more tokenizers

About 120 KB per language of held-out Wikipedia (FineWeb-2 for Hinglish). Bytes per token, higher is better. cl100k and o200k were measured in this release; Gemma 2, Llama 3, Qwen2.5 and mT5 were measured on the identical held-out text by the 0.2 release (their tokenizers have not changed; cl100k's numbers reproduce exactly).

| slice | tokenforge 32k | o200k (GPT-4o) | cl100k (GPT-4) | Gemma 2 (256k) | Llama 3 (128k) | Qwen2.5 (152k) | mT5 (250k) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 3.95 | **4.35** | 4.28 | 4.15 | 4.29 | 4.06 | 4.00 |
| Hindi | **7.59** | 7.57 | 2.59 | 6.05 | 4.81 | 2.74 | 6.67 |
| Bengali | **8.27** | 7.19 | 2.18 | 4.73 | 2.20 | 2.51 | 6.52 |
| Tamil | 7.69 | 6.35 | 2.01 | 4.90 | 2.01 | 2.40 | **8.57** |
| Telugu | 6.98 | 6.35 | 1.57 | 4.17 | 1.57 | 1.81 | **7.29** |
| Marathi | **8.16** | 6.87 | 2.55 | 5.59 | 4.61 | 2.75 | 6.67 |
| Hinglish | 3.83 | 3.30 | 2.94 | 3.26 | 2.99 | 2.93 | 3.30 |

mT5's 250k SentencePiece vocabulary is still ahead on Tamil and Telugu in-domain, and GPT-4o's 200k vocabulary on English. Full tables, including tokens per word and the same-corpus baselines, are in [`results/eval_report.md`](results/eval_report.md).

### 5. Where it loses

Seven scheduled Indian languages are not in the training corpus. Byte-level BPE still encodes them losslessly, but a vocabulary that never saw a script can only spend raw bytes on it:

| FLORES-200 | Gujarati | Kannada | Malayalam | Punjabi | Odia | Urdu | Assamese |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tokenforge premium | 10.5x | 9.1x | 13.1x | 11.0x | 11.4x | 6.6x | 2.5x |
| GPT-4o premium | 1.8x | 2.0x | 2.0x | 2.6x | 5.0x | 1.7x | 2.0x |

Assamese does well only because it shares the Bengali script. Growing the corpus to all 22 scheduled languages is the obvious next step; the pipeline (`scripts/build_corpus.py`) takes a new slice with one line.

## What is inside

**An Indic-aware pre-tokeniser** (`tokenforge/pretokenize.py`). Merges never cross a piece boundary, so this step decides what the vocabulary can ever represent. It follows GPT-2's rule with four changes. Each was ablated by retraining the model with that one rule off ([`results/ablation.md`](results/ablation.md)):

| rule | what it does | effect of removing it |
| --- | --- | --- |
| combining marks stay with their letter | `कि` is one piece, not `क` + `ि`, so BPE can learn syllables and words | Indic bytes per token fall by **48% to 62%**: almost twice the tokens |
| NFC normalisation first | one encoding for visually identical text | 60% of FLORES Bengali sentences are not NFC; normalising saves **7.5%** of tokens there |
| zero-width joiners stay inside the word | U+200C/U+200D choose conjunct shapes (`क्‍ष`, Marathi eyelash ra) and no longer cut words in three | within 0.4% either way: a correctness fix for rare words, not a compression win |
| digits in groups of three | numbers share digit tokens, as in GPT-4 and Llama 3 | whole-number pieces compress 1% to 3.5% better in-domain and the same on FLORES; grouping is kept for consistent number handling, which this ablation does not measure |

The same rule is written as one regular expression (`SPLIT_PATTERN`), used by the Hugging Face export; a test checks both give identical pieces on every held-out slice, and a fuzz test on random Unicode.

**A fast trainer** (`tokenforge/trainer.py`). Incremental pair counts indexed by the words that contain each pair, and a bucket queue with a heap over distinct counts, so finding the best pair is a heap peek rather than a scan over 300,000 pairs. 32,508 merges over 24.7 MB in pure Python on one core.

**A Rust core** (`rust/src/lib.rs`, PyO3 + rayon). The pre-tokeniser and BPE ported line for line, with a per-worker piece cache, releasing the GIL. Built automatically by `pip install` when a Rust toolchain is present; otherwise the pure-Python path is used with no change in output. Tested id-for-id against Python on every held-out slice and 20,000 random strings.

**Three more implementations, one set of ids.** The Hugging Face `tokenizer.json`, the browser encoder (`playground/tokenforge.js`) and a `tiktoken` encoding built from the same merges all produce exactly tokenforge's ids, each checked in tests or at build time.

**A pipeline API**: special tokens (`<|endoftext|>`, `<|pad|>`, `<|im_start|>`, `<|im_end|>`) that are plain text unless explicitly allowed, so user input cannot inject a control token; BOS/EOS; batching; padding and truncation with attention masks; a ChatML template.

## Reproduce

```bash
git clone https://github.com/Aviral02git/tokenforge && cd tokenforge
pip install -e ".[dev,experiment]"          # builds the Rust core if cargo is installed
python scripts/build_corpus.py              # rebuild the 24.7 MB corpus from public sources
tokenforge train --corpus data/corpus --vocab-size 32768 --out models/mine.json
python scripts/evaluate.py                  # results/eval_report.md
python scripts/lm_experiment.py             # results/lm_experiment.md (about 90 minutes on 2 CPU cores)
python scripts/benchmark.py                 # results/benchmark.md
python scripts/ablation.py                  # results/ablation.md (retrains three variants)
python scripts/build_playground.py          # docs/index.html
pytest                                      # 65 tests; TOKENFORGE_NO_RUST=1 for the pure-Python path
```

`evaluate.py` reads cl100k and o200k through `tiktoken`, and Gemma 2, Llama 3, Qwen2.5 and mT5 from the Hugging Face Hub when it can reach it; anything it cannot load is listed as missing rather than estimated.

## Engineering

- **Tests**: 65 tests and 97 subtests: round trips on every script, emoji ZWJ sequences, whitespace edge cases; property-based tests with Hypothesis (`decode(encode(x)) == NFC(x)` for any string, pieces always concatenate back); parity of the regex, Rust, Hugging Face and JavaScript implementations; special-token injection; padding and truncation.
- **CI** (`.github/workflows/ci.yml`): Python 3.10 to 3.14 on Linux, plus macOS and Windows, with and without the Rust core; ruff, mypy, `cargo clippy -D warnings`, `cargo test`; coverage.
- **Release** (`.github/workflows/release.yml`): abi3 wheels with the Rust core for Linux, macOS (x86-64 and arm64) and Windows via cibuildwheel, published to PyPI with trusted publishing on a `v*` tag.
- **Hub**: `python scripts/push_to_hub.py --repo <user>/tokenforge-32k` uploads the tokenizer with a model card, so `AutoTokenizer.from_pretrained("<user>/tokenforge-32k")` works.
- **Demo**: `docs/index.html` is a self-contained browser playground (GitHub Pages from `docs/`); `demo/app.py` is a Gradio app for Hugging Face Spaces.

## Repository layout

```
tokenforge/
├── tokenforge/            the package
│   ├── pretokenize.py     Indic-aware split, and the same rule as one regex
│   ├── trainer.py         incremental pair counts, bucket queue, merge loop
│   ├── tokenizer.py       Tokenizer: train, encode, batch, pad, chat template, save, load
│   ├── hf.py              Hugging Face tokenizer.json export
│   ├── cli.py             train, encode, decode, info, export-hf
│   └── data/tokenforge-32k.json
├── rust/                  optional Rust core (PyO3, rayon)
├── tests/                 unit, parity and property-based tests
├── scripts/               build_corpus, evaluate, lm_experiment, ablation, benchmark, build_playground, push_to_hub
├── playground/            browser encoder and page template
├── docs/index.html        built playground (GitHub Pages)
├── demo/                  Gradio Space
├── data/
│   ├── corpus/            seven training slices with sources and checksums
│   ├── eval/              seven in-domain held-out slices
│   └── flores200/         FLORES-200 devtest, 13 languages, evaluation only
├── docs/REPORT.md         technical report
└── results/               eval_report.md, lm_experiment.md, ablation.md, benchmark.md
```

## Corpus and licences

| slice | language | source | training bytes | licence |
| --- | --- | --- | ---: | --- |
| en | English | Wikipedia `20231101.en` | 9,008,972 | CC BY-SA 4.0 |
| hi | Hindi | Wikipedia `20231101.hi` | 2,615,689 | CC BY-SA 4.0 |
| bn | Bengali | Wikipedia `20231101.bn` | 2,604,527 | CC BY-SA 4.0 |
| ta | Tamil | Wikipedia `20231101.ta` | 2,611,459 | CC BY-SA 4.0 |
| te | Telugu | Wikipedia `20231101.te` | 2,603,813 | CC BY-SA 4.0 |
| mr | Marathi | Wikipedia `20231101.mr` | 2,629,608 | CC BY-SA 4.0 |
| hinglish | romanised Hindi mixed with English | FineWeb-2 `hin_Latn` | 2,602,646 | ODC-BY 1.0 |

`data/corpus/SOURCES.md` records configs, offsets, byte counts and SHA-256 digests. The code is MIT. The corpus is not mine to relicense: the Wikipedia slices need attribution and share-alike if redistributed, the Hinglish slice needs attribution, and FLORES-200 (evaluation only) is CC BY-SA 4.0 from Meta, attributed in `data/flores200/README.md`. The merge table is learned statistics over that text, not a copy of it, but how share-alike applies to a model trained on CC BY-SA text is not settled; keep the attribution with the model if you redistribute it.

## Limitations

- Trained on 24.7 MB across seven slices. Enough to learn a vocabulary for them, not enough to know every dialect, spelling or transliteration convention, and not trained at all on the other scheduled languages (section 5).
- The downstream experiment is small (an 8M-parameter model, a single seed, CPU training). It shows the direction and rough size of the effect, not what happens at billions of parameters.
- The Rust core classifies characters with Unicode 16 tables and Python 3.13 uses Unicode 15.1, so a character assigned in Unicode 16 can split differently between the two paths. Both stay lossless, and tests cover every character both versions know.
- The trainer is pure Python on one core. Fine for tens of megabytes; a multi-gigabyte corpus wants the trainer ported to Rust too.

## Licence

MIT for the code. See [LICENSE](LICENSE). Data carries its own licences, listed above.
