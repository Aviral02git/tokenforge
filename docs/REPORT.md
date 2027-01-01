# Why Indian languages cost more tokens, and what a 32k tokenizer can do about it

*Technical report for tokenforge 0.3. Every number here is reproduced by a script in this repository.*

## The problem

A language model never sees text. It sees token ids, and everything it costs, from the context window to the API bill to training compute, is counted in tokens. When a tokenizer is trained mostly on English, other languages pay more tokens for the same meaning.

FLORES-200 makes that cost measurable: 1,012 sentences translated by professionals from the same English originals into 200 languages. Divide a language's token count by English's and you get the *tokenization premium*, what a speaker pays for the same content. Under GPT-4's tokenizer (cl100k), a Telugu speaker pays **8.3x** the English token count; Tamil 7.6x, Bengali 5.8x, Marathi 5.1x, Hindi 4.8x. Their context window is effectively five to eight times smaller, and every request costs five to eight times more.

GPT-4o's tokenizer (o200k) cut that to 1.6x to 2.0x, largely by doubling the vocabulary to 200,019 tokens. The question behind tokenforge: how far can a *small* vocabulary, 32,768 tokens, get with the right design and the right data?

## Where the tokens go

Devanagari, Bengali, Tamil and Telugu are abugidas: a syllable is a consonant plus combining marks (vowel signs, viramas, nuktas, nasal marks). In UTF-8 each of those code points is three bytes. `कि` ("ki") is `क` + `ि`, six bytes.

Byte-level BPE, the algorithm behind GPT-2, GPT-4 and Llama, starts from the 256 byte values and repeatedly merges the most frequent adjacent pair. Before merging, a *pre-tokeniser* splits text into pieces, and no merge may cross a piece boundary. So the pre-tokeniser decides what the vocabulary can ever contain.

GPT-2's pre-tokeniser groups runs of *letters*. Unicode classifies `क` as a letter but `ि` as a mark, so the GPT-2 rule cuts every syllable in two. No amount of training can then produce a token for `कि`, let alone for a whole word. This is the single biggest reason English-first tokenizers are so expensive on Indic text, and it costs nothing to fix.

## Design

tokenforge keeps GPT-2's rule (contractions, a single leading space glued to the next word, letter, digit, symbol and whitespace runs) and changes four things.

**1. Combining marks stay with their letter.** A word is a run of letters, each followed by any marks. This is what lets BPE learn `कि`, then `किता`, then `किताब`.

**2. Zero-width joiners stay inside the word.** U+200D (ZWJ) and U+200C (ZWNJ) are invisible format characters that choose between conjunct shapes: `क्‍ष`, Marathi's eyelash ra, Telugu half forms. Unicode classifies them as neither letter nor mark, so a naive rule treats them as punctuation and cuts the word in three. The training corpus has 466 in Marathi and 952 in Telugu.

**3. Digits in groups of at most three.** GPT-4 does this so that numbers share tokens (`2026` and `20261231` reuse the same digit groups) rather than being memorised whole.

**4. NFC normalisation before everything.** The same visible word can be encoded in Unicode several ways: `क़` is one code point or `क` + nukta. Wikipedia text is NFC-normalised, so a model trained on it has never seen the other forms. Real-world text is messier than expected: 60% of FLORES Bengali sentences are *not* in NFC. Normalising them saves 7.5% of tokens on Bengali.

**What each rule is worth.** Each rule was switched off in turn and the model retrained from scratch on the same corpus (`scripts/ablation.py`):

| rule switched off | Hindi | Bengali | Tamil | Telugu | Marathi | English |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| marks split from letters (GPT-2 style) | -51% | -54% | -62% | -48% | -57% | +4% |
| joiners cut words | 0% | 0% | 0% | -0.3% | -0.1% | 0% |
| numbers kept whole | 0% | -0.1% | -0.1% | -0.1% | -0.2% | +0.2% |

*(Bytes per token on FLORES-200 devtest, change against the released model.)*

The cluster rule is the whole story: without it, every Indic script needs about twice the tokens, and the only gain is 4% on English, because vocabulary no longer spent on Indic syllables goes to English words. The joiner rule barely moves compression; it is a correctness fix, so that the few hundred words with conjuncts encode as words. Grouping digits costs 1% to 3.5% in-domain (Tamil Wikipedia is number-heavy) and nothing measurable on FLORES. It stays because GPT-4 and Llama 3 adopted it for consistent arithmetic, a benefit this ablation does not test. An ablation that found every rule helpful would have been suspicious.

## Training

The corpus is 24.7 MB: 9 MB of English Wikipedia, 2.6 MB each of Hindi, Bengali, Tamil, Telugu and Marathi Wikipedia, and 2.6 MB of romanised Hindi mixed with English (Hinglish) from FineWeb-2. English is over-represented on purpose, so the model is not "winning on Hindi by starving English".

The trainer (`tokenforge/trainer.py`) avoids the two things that make textbook BPE stall. It never recounts the corpus: an index maps each pair to the words containing it, so a merge touches only those words and updates counts incrementally. And it never scans for the best pair: pairs sit in buckets keyed by count, with a heap over the distinct counts, so the best pair is a heap peek. 32,508 merges plus 4 special tokens make the 32,768-token vocabulary.

## Results

**Premium on FLORES-200** (tokens divided by English tokens for the same sentences; lower is better):

| | Hindi | Bengali | Tamil | Telugu | Marathi |
| --- | ---: | ---: | ---: | ---: | ---: |
| tokenforge, 32k | **1.35x** | **1.37x** | **1.42x** | **1.65x** | **1.33x** |
| GPT-4o, 200k | 1.57x | 1.70x | 1.98x | 1.93x | 1.82x |
| GPT-4, 100k | 4.77x | 5.83x | 7.64x | 8.29x | 5.05x |

With a sixth of GPT-4o's vocabulary, tokenforge has a lower premium on all five scripts. In absolute terms it ties GPT-4o's bytes per token on Hindi and Telugu and beats it on Bengali, Tamil and Marathi. The price is English: 4.23 bytes per token against GPT-4o's 4.95. This comparison favours tokenforge in one way (its vocabulary spends tokens only on these languages, while GPT-4o covers hundreds) and penalises it in another (its corpus is a thousandth the size). It answers a narrow question honestly: what a small model trained for these languages should use.

**Does a language model benefit?** Compression is a proxy; the real test is a model. The same 8.1M-parameter GPT was trained from scratch with three tokenizers, all trained on the same corpus at the same 32,768 vocabulary, for the same number of steps and tokens per step. Scored in bits per byte on held-out text (comparable across tokenizers because it divides by bytes, not tokens):

| | mean | Hindi | Bengali | Tamil | Telugu | Marathi | Hinglish | English |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tokenforge | **1.583** | **1.260** | 1.234 | **1.207** | **1.371** | **1.223** | **2.518** | **2.266** |
| GPT-2 BPE | 1.761 | 1.507 | 1.484 | 1.400 | 1.592 | 1.491 | 2.580 | 2.274 |
| SentencePiece unigram | 1.593 | 1.286 | **1.210** | 1.211 | 1.375 | 1.234 | 2.528 | 2.309 |

Against GPT-2-style BPE, the same algorithm with the standard pre-tokeniser, the model is 10% better on average and 16% better on Hindi, and better on English too. Against SentencePiece unigram, the approach of T5, mT5 and Gemma, which has no letter/mark pre-tokeniser problem, the two are level. That is the interesting result: byte-level BPE, fixed at the pre-tokeniser, matches unigram language-model tokenization while keeping what makes byte-level BPE convenient: no unknown tokens, and a merge table that `tiktoken` and Hugging Face run as is.

## Engineering for real use

A tokenizer that only runs in one research script is not usable. tokenforge ships four implementations that are tested to agree id for id:

- **Python reference**, readable top to bottom, with a piece cache.
- **Rust core** (PyO3 + rayon), built automatically when a Rust toolchain is present. On the same vocabulary it encodes about twice as fast as OpenAI's `tiktoken` and about nine times faster than Hugging Face `tokenizers` on a 2-core machine.
- **Hugging Face `tokenizer.json`**, the pre-tokeniser written as one regular expression, so `AutoTokenizer` loads it with no tokenforge code.
- **JavaScript**, for the browser playground.

Getting them to agree surfaced real edge cases, each now a test: Python's `str.isspace` accepts the four ASCII information separators (U+001C to U+001F) while Unicode White_Space and regex `\s` do not; JavaScript's `\s` accepts U+FEFF; regex case-insensitivity folds `ſ` (long s) to `s`, so `'ſ` matched as a contraction in the regex and not in Python; and the Rust Unicode tables are one version ahead of Python 3.13's. Parity is checked on every held-out slice, every FLORES file and tens of thousands of random strings.

The pipeline API covers what a training loop needs: special tokens that are plain text unless explicitly allowed (so user input cannot inject `<|im_end|>`), BOS/EOS, batching, padding and truncation with attention masks, and a ChatML template.

## Limits

Seven scheduled Indian languages are absent from the corpus, and there tokenforge is worse than GPT-4 (Gujarati 10.5x, Malayalam 13.1x): a vocabulary that never saw a script spends a token per byte. The downstream experiment is one seed at 8M parameters on CPU. The trainer is pure Python. Each is a clear next step: a 22-language corpus, a multi-seed experiment at 100M parameters on a GPU, and a Rust trainer.
