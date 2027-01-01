# Downstream language-model experiment

Same GPT (8.1M parameters, 4 layers, d=192, context 128 tokens, tied embeddings) trained from scratch for 1500 steps of 16x128 tokens with each tokenizer. All three tokenizers were trained on the same 24.7 MB corpus at the same 32,768-token vocabulary. Scores are **bits per byte** on the first 40,000 characters of each held-out slice: lower is better, and it is comparable across tokenizers because it is normalised by bytes of text, not by tokens. Seed 0. Reproduce with `python scripts/lm_experiment.py`.

| slice | tokenforge | gpt2-bpe | unigram |
| --- | ---: | ---: | ---: |
| en | **2.266** | 2.274 | 2.309 |
| hi | **1.260** | 1.507 | 1.286 |
| bn | 1.234 | 1.484 | **1.210** |
| ta | **1.207** | 1.400 | 1.211 |
| te | **1.371** | 1.592 | 1.375 |
| mr | **1.223** | 1.491 | 1.234 |
| hinglish | **2.518** | 2.580 | 2.528 |
| **mean** | 1.583 | 1.761 | 1.593 |

| | tokenforge | gpt2-bpe | unigram |
| --- | ---: | ---: | ---: |
| corpus bytes per token | 5.67 | 3.89 | 5.27 |
| text seen in training (MB) | 17.4 | 12.0 | 16.2 |
| train time (s) | 1667 | 1525 | 1581 |

