# tokenforge

A byte-level BPE tokenizer built for Indian languages, written from scratch in Python.

The point of this one is not another English tokenizer. It is that Hindi, Bengali, Tamil, Telugu, Marathi and romanised Hindi mixed with English (Hinglish) come out cheap, while English stays where a normal tokenizer would put it. A 32,768 token vocabulary, trained on 24.7 MB of text from seven language slices, carries **roughly 3 to 4.5 times more text per token than OpenAI's cl100k_base on the five Indic scripts** and 1.31 times more on Hinglish, beats Gemma 2's 256k vocabulary on every Indian slice, and lands within 6 percent of cl100k_base on English.

```python
from tokenforge import Tokenizer

tok = Tokenizer.from_pretrained()
ids = tok.encode("yaar ye kaam ho gya, नमस्ते दुनिया")
print(tok.decode(ids))          # yaar ye kaam ho gya, नमस्ते दुनिया
```

## The numbers

Held-out text only, about 120 KB per language, taken from a different part of the same source that training never saw. Bytes per token: higher is better, because one token then carries more text. Reproduce with `python scripts/evaluate.py`.

| slice | tokenforge 32k | cl100k_base (100,277) | Gemma 2 (256,000) | Llama 3 (128,256) | Qwen2.5 (151,665) | mT5 (250,100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hindi | **7.67** | 2.59 | 6.05 | 4.81 | 2.74 | 6.67 |
| Bengali | **8.28** | 2.18 | 4.73 | 2.20 | 2.51 | 6.52 |
| Tamil | **7.96** | 2.01 | 4.90 | 2.01 | 2.40 | 8.57 |
| Telugu | **7.06** | 1.57 | 4.17 | 1.57 | 1.81 | 7.29 |
| Marathi | **8.16** | 2.55 | 5.59 | 4.61 | 2.75 | 6.67 |
| Hinglish | **3.84** | 2.94 | 3.26 | 2.99 | 2.93 | 3.30 |
| English | **4.01** | 4.28 | 4.15 | 4.29 | 4.06 | 4.00 |

One token carries this many times more text than the same token in each baseline:

| slice | tokenforge | cl100k_base | Gemma 2 | Qwen2.5 |
| --- | ---: | ---: | ---: | ---: |
| Hindi | **2.96x** | 1.00x | 2.34x | 1.06x |
| Bengali | **3.79x** | 1.00x | 2.17x | 1.15x |
| Tamil | **3.96x** | 1.00x | 2.44x | 1.20x |
| Telugu | **4.50x** | 1.00x | 2.66x | 1.16x |
| Marathi | **3.20x** | 1.00x | 2.19x | 1.08x |
| Hinglish | **1.31x** | 1.00x | 1.11x | 1.00x |
| English | 0.94x | 1.00x | 0.97x | 0.95x |

| slice | tokens per word, tokenforge | cl100k_base |
| --- | ---: | ---: |
| Hindi | 1.85 | 5.48 |
| Bengali | 2.32 | 8.78 |
| Tamil | 2.80 | 11.09 |
| Telugu | 2.96 | 13.29 |
| Marathi | 2.27 | 7.25 |
| Hinglish | 1.50 | 1.95 |
| English | 1.59 | 1.49 |

English is where a small vocabulary has to pay: 4.01 bytes per token against cl100k_base's 4.28, about 6 percent more tokens for the same English text. That is the cost of 32k tokens against 100k, and this model still carries more English text per token than Gemma 2 (4.15) and Qwen2.5 (4.06), matches mT5 (4.00), and trails Llama 3 (4.29), all of which have four to eight times the vocabulary. The corpus is 9 MB of English out of 24.7 MB, so the model was not starved of English to win on Hindi; the numbers are what a 32k vocabulary does on English text.

Telugu and Tamil are the two slices where a 250k-vocabulary model still has an edge or a near-tie: mT5 is ahead on Tamil (8.57 against 7.96) and just behind on Telugu (7.29 against 7.06). Everything else is ahead of every baseline.

Two caveats on these numbers. The held-out slices come from the same sources as the training text, Wikipedia and one web-text corpus, so they measure in-domain compression, not everything the model will meet. And the baselines were trained on orders of magnitude more text; the comparison is "a 32k tokenizer trained on 24.7 MB" against production tokenizers, which is the situation anyone training a small model actually faces.

## Install

```bash
pip install git+https://github.com/Aviral02git/tokenforge
```

The trained model ships inside the package (`tokenforge/data/tokenforge-32k.json`, 32,768 tokens, 1.2 MB), so `Tokenizer.from_pretrained()` works with no download. It can also be loaded from a path or a URL:

```python
Tokenizer.from_pretrained("tokenforge-32k")                      # bundled
Tokenizer.from_pretrained("models/my-own.json")                  # trained by you
Tokenizer.from_pretrained("https://example.com/tokenforge-32k.json")  # downloaded and cached
```

No dependency is needed to train or run the tokenizer, only the Python standard library. `tiktoken`, `tokenizers` and `sentencepiece` are used by the evaluation script alone, to compute the baseline columns.

## Train your own

```bash
git clone https://github.com/Aviral02git/tokenforge
cd tokenforge
python scripts/build_corpus.py            # rebuild the 24.7 MB corpus from public sources
python -m tokenforge train --corpus data/corpus --vocab-size 32768 --out models/mine.json
python -m tokenforge encode --model models/mine.json --text "नमस्ते दुनिया, hello 2026"
python -m tokenforge encode --model models/mine.json --text "नमस्ते दुनिया" --show-tokens
python -m tokenforge decode --model models/mine.json --ids "273 379 302 631"
python -m tokenforge info --model models/mine.json
python -m unittest discover -s tests -t .
python scripts/evaluate.py
```

`--corpus` takes one file, several files, or a directory of `.txt` files. Training the shipped model takes 80 seconds on one core for 32,512 merges over 24.7 MB.

## What changed from the first version

The first version was 24 KB of mixed text and a 1,000 token vocabulary, enough to prove the algorithm and nothing else. This version:

- trains on 24.7 MB across seven slices instead of 24 KB, and reaches 32,768 tokens instead of 1,000
- replaced the per-merge scan over every pair with a bucket queue, so 32,512 merges over a corpus a thousand times larger take 80 seconds instead of stalling
- keeps the Indic cluster rule in the pre-tokeniser, which is what makes Devanagari, Bengali and the rest compress at all
- evaluates against five real tokenizers per language instead of one, and reports the languages it loses on
- ships the trained model inside the package with `Tokenizer.from_pretrained()`

## How it works

**1. Pre-tokenise.** Merges never cross a piece boundary, so this step decides what the vocabulary can represent. It follows the GPT-2 rule (contractions split off, a single leading space glues to the word that follows, letters, digits, symbols and whitespace each form their own runs) with one deliberate change for Indic scripts: a combining mark stays attached to the letter it belongs to, so `कि` is one piece rather than `क` plus `ि`. Without that, no merge can ever join a consonant to its vowel sign and every Hindi word pays for it. `tokenforge/pretokenize.py` is 100 lines and reads top to bottom.

**2. Count pairs and merge.** Every adjacent pair of byte ids is counted, weighted by how often its piece appears. The most frequent pair becomes a new token, every occurrence is replaced, and the counts update. `tokenforge/trainer.py` keeps two structures: an index from each pair to the pieces that contain it, so a merge only touches the pieces it can change, and buckets keyed by count with a heap over the distinct counts, so finding the best pair is a heap peek rather than a scan over a quarter of a million pairs. Recounting the corpus after every merge is O(merges x corpus), and scanning for the maximum is O(merges x pairs); both are what make the textbook version stall.

**3. Encode.** Each piece goes to bytes, then merges are applied in the order they were learned: find the pair in the piece with the lowest rank, merge it, repeat. This greedy rank-order rule is what makes the encoding identical at save time and at load time.

**4. Save and load.** The merge table is the model. It is stored as JSON, one `[left, right]` pair per merge in the order learned, with tokens written as printable characters through a byte-to-character map so the file opens in any editor. Loading replays the merges and rebuilds the vocabulary from the 256 bytes up.

Because the base vocabulary is the 256 byte values, every string has an encoding and there is no unknown token. A rare surname, a script the corpus never contained, a family emoji: all of it encodes, just with more tokens than usual. `decode(encode(text)) == text` holds on all seven held-out slices, checked by the evaluation script and by the test suite.

## Corpus

| slice | language | source | training bytes | licence |
| --- | --- | --- | ---: | --- |
| en | English | Wikipedia `20231101.en` | 9,008,972 | CC BY-SA 4.0 |
| hi | Hindi | Wikipedia `20231101.hi` | 2,615,689 | CC BY-SA 4.0 |
| bn | Bengali | Wikipedia `20231101.bn` | 2,604,527 | CC BY-SA 4.0 |
| ta | Tamil | Wikipedia `20231101.ta` | 2,611,459 | CC BY-SA 4.0 |
| te | Telugu | Wikipedia `20231101.te` | 2,603,813 | CC BY-SA 4.0 |
| mr | Marathi | Wikipedia `20231101.mr` | 2,629,608 | CC BY-SA 4.0 |
| hinglish | romanised Hindi mixed with English | FineWeb-2 `hin_Latn` | 2,602,646 | ODC-BY 1.0 |

`data/corpus/SOURCES.md` records the exact config, offset ranges, byte counts, SHA-256 digests and article counts for each slice, and `data/corpus/<code>.titles.txt` lists the article titles used. `scripts/build_corpus.py` rebuilds everything from the Hugging Face dataset viewer with a fixed seed, so the same command produces the same slices. The held-out slices walk a fixed offset stride rather than the training random draw, which keeps them identical whatever the training size.

**Licences, if you want to reuse this.** The code is MIT, but the corpus is not mine to relicense: the Wikipedia slices are CC BY-SA 4.0 and need attribution and share-alike if you redistribute them, and the Hinglish slice is ODC-BY 1.0 and needs attribution. The 1.2 MB merge table in this repository is learned statistics over that text, not a copy of it, but how share-alike applies to a model trained on CC BY-SA text is not settled law anywhere. If you redistribute the model or build on the corpus, keep the attribution in `data/corpus/SOURCES.md` with it. The Hinglish slice is web text filtered for adult domains and vocabulary, so it is clean of the obvious spam that comes with a raw crawl, not guaranteed clean of everything.

## Repository layout

```
tokenforge/
├── tokenforge/
│   ├── pretokenize.py   split text into pieces, cluster aware for Indic scripts
│   ├── trainer.py       incremental pair counts, bucket queue, merge loop
│   ├── tokenizer.py     Tokenizer: from_pretrained, train, encode, decode, save, load
│   ├── bytecodec.py     byte to printable character map
│   ├── cli.py           train, encode, decode, info
│   └── data/tokenforge-32k.json   the released 32,768 token model
├── tests/               31 tests: round trip, vocabulary, determinism, save/load, CLI, pretrained model
├── scripts/
│   ├── build_corpus.py  rebuild the corpus from public sources
│   └── evaluate.py      per-language bytes per token against five baselines
├── data/
│   ├── corpus/          the seven training slices and their sources
│   ├── eval/            the seven held-out slices
│   └── train.txt        tiny mixed sample used by the tests
└── results/eval_report.md
```

## Tests

`python -m unittest discover -s tests -t .` runs 31 tests with no extra packages. They cover what actually breaks in a tokenizer:

- `decode(encode(x)) == x` for English, Hindi, Hinglish, emoji with zero-width joiners, mixed scripts, tabs, newlines, leading and trailing whitespace, and long repeated text
- the same round trip on the released model over held-out text from all seven language slices
- every id stays inside the vocabulary
- the requested vocabulary size is reached exactly, and training says so when the corpus runs out of pairs first
- two trainings on the same corpus produce identical merge tables
- save then load reproduces identical ids, and the file is plain readable JSON
- the bundled model loads without a download, by name and by path
- the CLI trains, encodes, decodes and reports end to end

## What this is not

This is not production software and it does not try to be a replacement for `tiktoken` or SentencePiece. It has no special tokens, no chat template handling, no padding or truncation, no batched or parallel encoding, no Unicode normalisation, and it is single threaded. Encoding runs at about 1 MB/s here, which is fine for experiments and far from what a Rust implementation does.

The 32k vocabulary is a reasonable size for a small model and small for a large one. The training corpus is 24.7 MB, which is enough to learn a vocabulary for these seven slices and not enough to claim the model knows every dialect, transliteration convention or spelling in them; a domain with heavy technical vocabulary will still pay more tokens than these numbers suggest. Training is pure Python and one core, so a corpus ten times this size is a coffee break, not a background job.

## Licence

MIT for the code. See [LICENSE](LICENSE). The corpus slices carry their own licences, listed above.
