# tokenforge evaluation

Model `tokenforge/data/tokenforge-32k.json`: 32,768 tokens (32,508 merges, 4 special tokens), normalisation NFC. Reproduce with `python scripts/evaluate.py`.

## 1. In-domain held-out text: bytes per token (higher is better)

About 120 KB per language from the same sources as training (Wikipedia, FineWeb-2 for Hinglish), taken from offsets training never saw.

| slice | tokenforge 32k (32,768) | cl100k_base (GPT-4) (100,277) | o200k_base (GPT-4o) (200,019) | GPT-2 BPE, same corpus (32,768) | Unigram, same corpus (32,768) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 3.95 | 4.28 | **4.35** | 4.10 | 3.49 |
| Hindi | **7.59** | 2.59 | 7.57 | 3.74 | 6.85 |
| Bengali | **8.27** | 2.18 | 7.19 | 3.67 | 8.13 |
| Tamil | **7.69** | 2.01 | 6.35 | 3.60 | 6.96 |
| Telugu | **6.98** | 1.57 | 6.35 | 3.53 | 6.38 |
| Marathi | **8.16** | 2.55 | 6.87 | 3.60 | 7.96 |
| Hinglish (romanised) | 3.83 | 2.94 | 3.30 | **4.00** | 3.67 |

### Tokens per word (lower is better)

| slice | tokenforge 32k | cl100k_base (GPT-4) | o200k_base (GPT-4o) | GPT-2 BPE, same corpus | Unigram, same corpus |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 1.61 | 1.49 | **1.46** | 1.55 | 1.82 |
| Hindi | **1.87** | 5.48 | 1.87 | 3.80 | 2.07 |
| Bengali | **2.32** | 8.78 | 2.67 | 5.22 | 2.36 |
| Tamil | **2.89** | 11.09 | 3.51 | 6.19 | 3.20 |
| Telugu | **2.99** | 13.29 | 3.28 | 5.91 | 3.27 |
| Marathi | **2.27** | 7.25 | 2.69 | 5.13 | 2.32 |
| Hinglish (romanised) | 1.50 | 1.95 | 1.74 | **1.44** | 1.56 |

## 2. Out-of-domain: FLORES-200 devtest, the six trained scripts

FLORES-200 is 1,012 sentences from WikiNews, WikiJunior and WikiVoyage, translated by professionals from the same English originals. None of it is in the training corpus, and the register (news, travel, children's encyclopaedia) differs from the Wikipedia articles tokenforge was trained on.

Bytes per token (higher is better):

| language | tokenforge 32k (32,768) | cl100k_base (GPT-4) (100,277) | o200k_base (GPT-4o) (200,019) | GPT-2 BPE, same corpus (32,768) | Unigram, same corpus (32,768) |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 4.23 | 4.90 | **4.95** | 4.41 | 4.01 |
| Hindi | 7.96 | 2.61 | **7.99** | 3.89 | 7.72 |
| Bengali | **8.00** | 2.18 | 7.58 | 3.62 | 7.05 |
| Tamil | 9.48 | 2.03 | 7.94 | 3.64 | **9.48** |
| Telugu | **6.84** | 1.57 | 6.84 | 3.55 | 6.42 |
| Marathi | **8.55** | 2.60 | 7.28 | 3.68 | 8.44 |

Tokenization premium, tokens for the language divided by tokens for the same 1,012 sentences in English under the same tokenizer (1.00x is parity, lower is better):

| language | tokenforge 32k | cl100k_base (GPT-4) | o200k_base (GPT-4o) | GPT-2 BPE, same corpus | Unigram, same corpus |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | **1.00x** | **1.00x** | **1.00x** | **1.00x** | **1.00x** |
| Hindi | 1.35x | 4.77x | 1.57x | 2.88x | **1.32x** |
| Bengali | **1.37x** | 5.83x | 1.70x | 3.16x | 1.48x |
| Tamil | 1.42x | 7.64x | 1.98x | 3.84x | **1.34x** |
| Telugu | **1.65x** | 8.29x | 1.93x | 3.31x | 1.66x |
| Marathi | 1.33x | 5.05x | 1.82x | 3.21x | **1.27x** |

## 3. Languages tokenforge was not trained on (FLORES-200 devtest)

Seven scheduled Indian languages outside the training corpus. Byte-level BPE still encodes them losslessly, but a vocabulary that never saw a script can only spend bytes on it; Assamese is the exception that shares the Bengali script. This is where the next version's corpus has to grow.

Bytes per token (higher is better):

| language | tokenforge 32k (32,768) | cl100k_base (GPT-4) (100,277) | o200k_base (GPT-4o) (200,019) | GPT-2 BPE, same corpus (32,768) | Unigram, same corpus (32,768) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gujarati | 1.00 | 1.59 | **6.90** | 1.32 | 1.00 |
| Kannada | 1.32 | 1.56 | **7.11** | 1.32 | 1.00 |
| Malayalam | 1.00 | 1.70 | **7.85** | 1.01 | 1.00 |
| Punjabi | 1.00 | 1.61 | **4.91** | 1.33 | 1.01 |
| Odia | 1.01 | 1.07 | **2.71** | 1.01 | 1.01 |
| Urdu | 1.12 | 1.96 | **5.24** | 1.37 | 1.00 |
| Assamese | 4.21 | 2.00 | **6.28** | 3.33 | 3.39 |

Tokenization premium, tokens for the language divided by tokens for the same 1,012 sentences in English under the same tokenizer (1.00x is parity, lower is better):

| language | tokenforge 32k | cl100k_base (GPT-4) | o200k_base (GPT-4o) | GPT-2 BPE, same corpus | Unigram, same corpus |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gujarati | 10.52x | 7.66x | **1.79x** | 8.36x | 9.99x |
| Kannada | 9.06x | 8.86x | **1.97x** | 9.45x | 11.30x |
| Malayalam | 13.06x | 8.94x | **1.96x** | 13.61x | 12.40x |
| Punjabi | 10.96x | 7.89x | **2.62x** | 8.62x | 10.30x |
| Odia | 11.42x | 12.43x | **4.99x** | 11.87x | 10.82x |
| Urdu | 6.60x | 4.37x | **1.65x** | 5.62x | 7.00x |
| Assamese | 2.54x | 6.18x | **1.99x** | 3.35x | 2.98x |

## 4. Why NFC matters on real text

Share of FLORES sentences that are *not* already in NFC, and what normalising them saves. Wikipedia training text is NFC, so un-normalised input meets a vocabulary that has never seen its byte sequences.

| language | not NFC | tokens, raw | tokens, NFC | saved |
| --- | ---: | ---: | ---: | ---: |
| Hindi | 9.2% | 42,690 | 42,482 | +0.49% |
| Bengali | 60.2% | 46,716 | 43,209 | +7.51% |
| Tamil | 0.2% | 44,578 | 44,575 | +0.01% |
| Telugu | 0.1% | 51,858 | 51,845 | +0.03% |
| Marathi | 0.0% | 41,698 | 41,698 | +0.00% |

## Round trip

`decode(encode(text)) == text` on every in-domain slice: **exact**.

## Baselines

- cl100k_base (GPT-4), 100,277 tokens, from `tiktoken cl100k_base`
- o200k_base (GPT-4o), 200,019 tokens, from `tiktoken o200k_base`
- GPT-2 BPE, same corpus, 32,768 tokens, from `results/lm_work/gpt2-bpe-32k.json`
- Unigram, same corpus, 32,768 tokens, from `results/lm_work/unigram-32k.model`
- not available in this run: Gemma 2: could not load unsloth/gemma-2-2b/tokenizer.model (needs the Hugging Face Hub)
- not available in this run: Llama 3: could not load unsloth/llama-3-8b/tokenizer.json (needs the Hugging Face Hub)
- not available in this run: Qwen2.5: could not load Qwen/Qwen2.5-0.5B/tokenizer.json (needs the Hugging Face Hub)
- not available in this run: mT5: could not load google/mt5-small/spiece.model (needs the Hugging Face Hub)

