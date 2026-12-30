# tokenforge evaluation

Training corpus: `data/train.txt` (24,286 bytes). Every slice below except the last one is text the tokenizer never saw.

## Vocab target 500 (500 tokens, 244 merges, trained in 0.1s)

| slice | bytes | tokens | bytes/token | tokens/word | cl100k tokens | cl100k bytes/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English (held out) | 1,726 | 873 | 1.98 | 2.89 | 345 | 5.00 |
| Hindi (held out) | 2,549 | 667 | 3.82 | 3.13 | 1,006 | 2.53 |
| Hinglish (held out) | 1,052 | 634 | 1.66 | 3.27 | 317 | 3.32 |
| Python code (held out) | 1,126 | 748 | 1.51 | 6.99 | 299 | 3.77 |
| Training corpus (for reference) | 24,286 | 9,425 | 2.58 | 3.23 | 7,730 | 3.14 |

## Vocab target 1000 (1000 tokens, 744 merges, trained in 0.2s)

| slice | bytes | tokens | bytes/token | tokens/word | cl100k tokens | cl100k bytes/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English (held out) | 1,726 | 627 | 2.75 | 2.08 | 345 | 5.00 |
| Hindi (held out) | 2,549 | 487 | 5.23 | 2.29 | 1,006 | 2.53 |
| Hinglish (held out) | 1,052 | 474 | 2.22 | 2.44 | 317 | 3.32 |
| Python code (held out) | 1,126 | 623 | 1.81 | 5.82 | 299 | 3.77 |
| Training corpus (for reference) | 24,286 | 6,520 | 3.72 | 2.24 | 7,730 | 3.14 |

## Vocab target 2000 (1634 tokens, 1378 merges, trained in 0.3s)

| slice | bytes | tokens | bytes/token | tokens/word | cl100k tokens | cl100k bytes/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English (held out) | 1,726 | 546 | 3.16 | 1.81 | 345 | 5.00 |
| Hindi (held out) | 2,549 | 422 | 6.04 | 1.98 | 1,006 | 2.53 |
| Hinglish (held out) | 1,052 | 400 | 2.63 | 2.06 | 317 | 3.32 |
| Python code (held out) | 1,126 | 550 | 2.05 | 5.14 | 299 | 3.77 |
| Training corpus (for reference) | 24,286 | 5,102 | 4.76 | 1.75 | 7,730 | 3.14 |

