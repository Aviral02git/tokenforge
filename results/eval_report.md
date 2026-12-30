# tokenforge evaluation

Model: `tokenforge/data/tokenforge-32k.json` (32,768 tokens, 32,512 merges). Held-out text only: every slice below was withheld from training and comes from a different offset range of the same source.

## Bytes per token

| slice | bytes | tokenforge | cl100k_base (100,277) | Gemma 2 (256,000) | Llama 3 (128,256) | Qwen2.5 (151,665) | mT5 (250,100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 123,007 | **4.01** | 4.28 | 4.15 | 4.29 | 4.06 | 4.00 |
| Hindi | 121,883 | **7.67** | 2.59 | 6.05 | 4.81 | 2.74 | 6.67 |
| Bengali | 163,294 | **8.28** | 2.18 | 4.73 | 2.20 | 2.51 | 6.52 |
| Tamil | 120,590 | **7.96** | 2.01 | 4.90 | 2.01 | 2.40 | 8.57 |
| Telugu | 121,224 | **7.06** | 1.57 | 4.17 | 1.57 | 1.81 | 7.29 |
| Marathi | 124,147 | **8.16** | 2.55 | 5.59 | 4.61 | 2.75 | 6.67 |
| Hinglish (romanised) | 122,571 | **3.84** | 2.94 | 3.26 | 2.99 | 2.93 | 3.30 |

## How much more text fits in one token than cl100k_base

| slice | tokenforge | cl100k_base | Gemma 2 | Llama 3 | Qwen2.5 | mT5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | **0.94x** | 1.00x | 0.97x | 1.00x | 0.95x | 0.94x |
| Hindi | **2.96x** | 1.00x | 2.34x | 1.86x | 1.06x | 2.58x |
| Bengali | **3.79x** | 1.00x | 2.17x | 1.01x | 1.15x | 2.99x |
| Tamil | **3.96x** | 1.00x | 2.44x | 1.00x | 1.20x | 4.27x |
| Telugu | **4.50x** | 1.00x | 2.66x | 1.00x | 1.16x | 4.64x |
| Marathi | **3.20x** | 1.00x | 2.19x | 1.81x | 1.08x | 2.61x |
| Hinglish (romanised) | **1.31x** | 1.00x | 1.11x | 1.02x | 1.00x | 1.12x |

A number above 1.00 means one token carries more text than it does in cl100k_base.

## Tokens per word

| slice | tokenforge | cl100k_base | Gemma 2 | Llama 3 | Qwen2.5 | mT5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 1.59 | 1.49 | 1.53 | 1.48 | 1.57 | 1.59 |
| Hindi | 1.85 | 5.48 | 2.35 | 2.95 | 5.17 | 2.13 |
| Bengali | 2.32 | 8.78 | 4.06 | 8.72 | 7.65 | 2.94 |
| Tamil | 2.80 | 11.09 | 4.55 | 11.09 | 9.28 | 2.60 |
| Telugu | 2.96 | 13.29 | 5.00 | 13.29 | 11.50 | 2.86 |
| Marathi | 2.27 | 7.25 | 3.31 | 4.01 | 6.73 | 2.77 |
| Hinglish (romanised) | 1.50 | 1.95 | 1.76 | 1.92 | 1.96 | 1.74 |

## Round trip

`decode(encode(text)) == text` exactly on all 7 held-out slices, including the three non-Latin scripts.

## Baselines

- cl100k_base, 100,277 tokens, from `pip install tiktoken`
- Gemma 2, 256,000 tokens, from `unsloth/gemma-2-2b/tokenizer.model`
- Llama 3, 128,256 tokens, from `unsloth/llama-3-8b/tokenizer.json`
- Qwen2.5, 151,665 tokens, from `Qwen/Qwen2.5-0.5B/tokenizer.json`
- mT5, 250,100 tokens, from `google/mt5-small/spiece.model`

