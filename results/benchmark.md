# Encoding throughput

1,799 documents, 0.90 MB, all seven held-out slices. Every engine runs the tokenforge-32k vocabulary and pre-tokenisation rule, and every engine's ids were checked against tokenforge's before timing. Median of 5 runs on x86_64, 2 logical cores, Python 3.13.18. Reproduce with `python scripts/benchmark.py`.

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

