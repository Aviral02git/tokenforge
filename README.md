# tokenforge

A byte-level BPE tokenizer written from scratch in Python. It trains a merge table on your own text, saves it as JSON, and encodes and decodes anything that is valid UTF-8: English, Hindi, Hinglish, emoji, code, all in the same vocabulary.

No tokenizer library is used for the implementation. The only dependency is the Python standard library. `tiktoken` is optional and only used by the evaluation script, to print a reference number next to my own.

```python
from tokenforge import ByteLevelBPE

tokenizer = ByteLevelBPE.train(open("data/train.txt", encoding="utf-8").read(), vocab_size=1000)
ids = tokenizer.encode("नमस्ते दुनिया, yaar ye kaam ho gya 😀")
tokenizer.decode(ids)  # 'नमस्ते दुनिया, yaar ye kaam ho gya 😀'
```

## Why byte level

The base vocabulary is the 256 byte values, so every string has an encoding and there is no unknown token to handle. A rare surname, a symbol from a script the corpus never contained, a family emoji: all of it encodes, just with more tokens than usual. Nothing the model can predict is ever an invalid string.

## Run it

```bash
git clone https://github.com/Aviral02git/tokenforge
cd tokenforge
pip install -e .          # optional, gives you the `tokenforge` command

# train a merge table on the sample corpus
python -m tokenforge train --corpus data/train.txt --vocab-size 1000 --out models/sample-1k.json

# encode and decode
python -m tokenforge encode --model models/sample-1k.json --text "नमस्ते दुनिया, hello 2026"
python -m tokenforge encode --model models/sample-1k.json --text "नमस्ते दुनिया" --show-tokens
python -m tokenforge decode --model models/sample-1k.json --ids "273 379 302 631"

# what is inside the table
python -m tokenforge info --model models/sample-1k.json

# tests, no extra packages needed
python -m unittest discover -s tests -t .

# held-out evaluation, writes results/eval_report.md
python scripts/evaluate.py
```

`models/sample-1k.json` is committed, so the encode and decode commands work right after cloning, before you train anything.

## Measured numbers

Trained on `data/train.txt` (24,286 bytes: English, Hindi, Hinglish, Python and JavaScript code, logs and numbers). Everything except the last row is text the tokenizer never saw. `cl100k_base` is OpenAI's ~100k vocabulary tokenizer, shown for scale. Reproduce with `python scripts/evaluate.py`.

**1,000 tokens (744 merges), trained in 0.2 s**

| held-out slice | bytes | tokens | bytes/token | tokens/word | cl100k tokens | cl100k bytes/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 1,726 | 627 | 2.75 | 2.08 | 345 | 5.00 |
| Hindi | 2,549 | 487 | **5.23** | 2.29 | 1,006 | 2.53 |
| Hinglish | 1,052 | 474 | 2.22 | 2.44 | 317 | 3.32 |
| Python code | 1,126 | 623 | 1.81 | 5.82 | 299 | 3.77 |
| training corpus (reference) | 24,286 | 6,520 | 3.72 | 2.24 | 7,730 | 3.14 |

**1,634 tokens (1,378 merges), trained in 0.3 s**

| held-out slice | bytes | tokens | bytes/token | cl100k bytes/token |
| --- | ---: | ---: | ---: | ---: |
| English | 1,726 | 546 | 3.16 | 5.00 |
| Hindi | 2,549 | 422 | **6.04** | 2.53 |
| Hinglish | 1,052 | 400 | 2.63 | 3.32 |
| Python code | 1,126 | 550 | 2.05 | 3.77 |

Read this honestly. A 1,000 token vocabulary loses to a 100,000 token vocabulary on English and on code, which is what you would expect, because it has a hundredth of the merge budget and cl100k was trained on a lot more English. The interesting row is Hindi: my model packs about twice as many bytes into a token as cl100k does, at a fraction of the vocabulary size, because the corpus it learned from actually contains Hindi. That is the whole argument for training your own tokenizer on your own data.

The second table also shows the trade: going from 1,000 to 1,634 tokens gains about 14 percent compression on English and 15 percent on Hindi, and training stops at 1,634 because the 24 KB corpus runs out of pairs that appear more than once. On a real corpus the same command takes you to 8k or 32k without any code change.

## How it works

**1. Pre-tokenise.** Merges never cross a piece boundary, so this step decides what the vocabulary can represent. It follows the GPT-2 rule: contractions split off (`'ll`, `'re`), a single leading space glues to the word that follows, letters, digits, symbols and whitespace each form their own runs. One deliberate change for Indic scripts: a combining mark stays attached to the letter it belongs to, so `कि` is one piece rather than `क` plus `ि`. Without that, no merge can ever join a consonant to its vowel sign, and every Hindi word pays for it. `tokenforge/pretokenize.py` is 100 lines and reads top to bottom.

**2. Count pairs and merge.** Every adjacent pair of byte ids is counted, weighted by how often its word appears. The most frequent pair becomes a new token, every occurrence is replaced, and the counts update. Ties break on the pair itself, so two runs on the same corpus produce byte-identical tables.

Counting pairs over the whole corpus after every merge is the obvious implementation and the one that stalls, because the work grows with merges times corpus size. `tokenforge/trainer.py` keeps an index from each pair to the words that contain it, so a merge only touches the words it can change. On this 24 KB corpus, 300 merges take 0.09 s with the index and 0.63 s without it, and the gap widens with corpus size because the plain loop rescans every token after every merge. The full 1,378 merges take 0.3 s.

**3. Encode.** Each piece goes to bytes, then merges are applied in the order they were learned: find the pair in the piece with the lowest rank, merge it, repeat. This is the standard greedy rank-order rule, and it is what makes the encoding identical at save time and at load time.

**4. Save and load.** The merge table is the model. It is stored as JSON, one `[left, right]` pair per merge in the order learned, with tokens written as printable characters through a byte-to-character map so the file can be read in any editor. Loading replays the merges and rebuilds the vocabulary from the 256 bytes up, which reproduces the original encoding exactly.

## Repository layout

```
tokenforge/
├── tokenforge/
│   ├── pretokenize.py   split text into pieces, cluster aware for Indic scripts
│   ├── trainer.py       pair counting, incremental index, merge loop
│   ├── tokenizer.py     ByteLevelBPE: train, encode, decode, save, load
│   ├── bytecodec.py     byte to printable character map
│   └── cli.py           train, encode, decode, info
├── tests/               25 tests: round-trip, vocabulary, determinism, save/load, CLI
├── scripts/evaluate.py  held-out compression report, optional tiktoken comparison
├── data/                training corpus and four held-out slices
├── models/sample-1k.json
└── results/eval_report.md
```

## Tests

`python -m unittest discover -s tests -t .` runs 25 tests with no extra packages. They cover what actually breaks in a tokenizer:

- decode(encode(x)) == x for English, Hindi, Hinglish, emoji with zero-width joiners, mixed scripts, tabs, newlines, leading and trailing whitespace, and long repeated text
- every id stays inside the vocabulary
- the requested vocabulary size is reached exactly, and training says so when the corpus runs out of pairs first
- two trainings on the same corpus produce identical merge tables
- save then load reproduces identical ids, and the file is plain readable JSON
- the CLI trains, encodes, decodes and reports end to end

## What this is not

This is a learning implementation, not production software. It has no special tokens, no chat template handling, no padding or truncation, no batched or parallel encoding, no Unicode normalisation, and it is single threaded. Encoding runs at about 1 MB/s here, which is fine for experiments and far from what a Rust implementation does.

The sample corpus is 24 KB, which is why the numbers above stop at 1,634 tokens. The code does not care about corpus size; point `--corpus` at a few hundred megabytes and ask for 32,000 tokens and you get a usable tokenizer, just slowly.

## Licence

MIT. See [LICENSE](LICENSE).
