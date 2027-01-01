# Pre-tokeniser ablation

Each column retrains the 32,768-token model on the same 24.7 MB corpus with one rule switched off. Bytes per token, higher is better; the change against the released model is in brackets. Reproduce with `python scripts/ablation.py`.

| text | released | no-joiners | whole-numbers | no-clusters |
| --- | ---: | ---: | ---: | ---: |
| en | 3.95 | 3.95 (+0.0%) | 4.01 (+1.6%) | 4.12 (+4.5%) |
| hi | 7.59 | 7.59 (-0.1%) | 7.68 (+1.1%) | 3.76 (-50.5%) |
| bn | 8.27 | 8.28 (+0.0%) | 8.28 (+0.0%) | 3.69 (-55.4%) |
| ta | 7.69 | 7.69 (+0.0%) | 7.96 (+3.5%) | 3.56 (-53.7%) |
| te | 6.98 | 6.95 (-0.4%) | 7.09 (+1.6%) | 3.53 (-49.4%) |
| mr | 8.16 | 8.16 (+0.0%) | 8.16 (+0.0%) | 3.62 (-55.6%) |
| hinglish | 3.83 | 3.83 (+0.0%) | 3.84 (+0.2%) | 4.00 (+4.5%) |
| FLORES eng_Latn | 4.23 | 4.23 (+0.0%) | 4.24 (+0.2%) | 4.40 (+4.0%) |
| FLORES hin_Deva | 7.96 | 7.96 (+0.0%) | 7.96 (-0.0%) | 3.89 (-51.1%) |
| FLORES ben_Beng | 8.00 | 8.00 (-0.0%) | 7.99 (-0.1%) | 3.68 (-54.0%) |
| FLORES tam_Taml | 9.48 | 9.48 (+0.0%) | 9.47 (-0.1%) | 3.64 (-61.6%) |
| FLORES tel_Telu | 6.84 | 6.82 (-0.3%) | 6.83 (-0.1%) | 3.55 (-48.1%) |
| FLORES mar_Deva | 8.55 | 8.55 (-0.1%) | 8.54 (-0.2%) | 3.69 (-56.9%) |
| tokens for a line of numbers | 36 | 36 | 34 | 34 |

