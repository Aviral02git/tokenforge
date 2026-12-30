# tokenforge evaluation

Model: `tokenforge/data/tokenforge-32k.json` (32,768 tokens, 32,512 merges). Held-out text only: every slice below was withheld from training and comes from a different offset range of the same source.

## Bytes per token

| slice | bytes | tokenforge | cl100k_base (100,277) | Gemma 2 (256,000) | Llama 3 (128,256) | Qwen2.5 (151,665) | mT5 (250,100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 126,360 | **3.40** | 3.89 | 3.43 | 3.92 | 3.36 | 3.84 |
| Hindi | 120,888 | **8.05** | 2.60 | 6.01 | 4.79 | 2.74 | 6.34 |
| Bengali | 121,976 | **8.85** | 2.18 | 4.69 | 2.20 | 2.49 | 6.65 |
| Tamil | 120,757 | **9.49** | 2.04 | 5.69 | 2.04 | 2.49 | 9.38 |
| Telugu | 132,680 | **6.65** | 1.57 | 4.07 | 1.57 | 1.80 | 7.02 |
| Marathi | 120,309 | **8.56** | 2.56 | 5.65 | 4.65 | 2.75 | 6.84 |
| Hinglish (romanised) | 120,245 | **3.80** | 2.84 | 3.14 | 2.88 | 2.83 | 3.20 |

## How much more text fits in one token than cl100k_base

| slice | tokenforge | cl100k_base | Gemma 2 | Llama 3 | Qwen2.5 | mT5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | **0.87x** | 1.00x | 0.88x | 1.01x | 0.87x | 0.99x |
| Hindi | **3.09x** | 1.00x | 2.31x | 1.84x | 1.05x | 2.44x |
| Bengali | **4.05x** | 1.00x | 2.15x | 1.01x | 1.14x | 3.05x |
| Tamil | **4.65x** | 1.00x | 2.79x | 1.00x | 1.22x | 4.60x |
| Telugu | **4.22x** | 1.00x | 2.58x | 1.00x | 1.15x | 4.46x |
| Marathi | **3.34x** | 1.00x | 2.21x | 1.82x | 1.08x | 2.67x |
| Hinglish (romanised) | **1.34x** | 1.00x | 1.11x | 1.01x | 0.99x | 1.13x |

A number above 1.00 means one token carries more text than it does in cl100k_base.

## Tokens per word

| slice | tokenforge | cl100k_base | Gemma 2 | Llama 3 | Qwen2.5 | mT5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 1.93 | 1.69 | 1.91 | 1.67 | 1.95 | 1.71 |
| Hindi | 1.70 | 5.26 | 2.28 | 2.86 | 5.00 | 2.16 |
| Bengali | 2.12 | 8.58 | 4.00 | 8.51 | 7.51 | 2.82 |
| Tamil | 2.54 | 11.80 | 4.24 | 11.80 | 9.67 | 2.57 |
| Telugu | 3.12 | 13.17 | 5.10 | 13.17 | 11.49 | 2.96 |
| Marathi | 2.21 | 7.38 | 3.34 | 4.07 | 6.86 | 2.76 |
| Hinglish (romanised) | 1.48 | 1.97 | 1.78 | 1.95 | 1.98 | 1.75 |

## Round trip

`decode(encode(text)) == text` exactly on all 7 held-out slices, including the three non-Latin scripts.

## Baselines

- cl100k_base, 100,277 tokens, from `pip install tiktoken`
- Gemma 2, 256,000 tokens, from `unsloth/gemma-2-2b/tokenizer.model`
- Llama 3, 128,256 tokens, from `unsloth/llama-3-8b/tokenizer.json`
- Qwen2.5, 151,665 tokens, from `Qwen/Qwen2.5-0.5B/tokenizer.json`
- mT5, 250,100 tokens, from `google/mt5-small/spiece.model`

