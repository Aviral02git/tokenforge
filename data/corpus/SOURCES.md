# Corpus sources

Rebuild with `python scripts/build_corpus.py`. Training slices live in
`data/corpus/<code>.txt`, held-out slices in `data/eval/<code>.txt`. The two
are drawn from disjoint offset ranges of the same dataset, so no article or
web page appears in both.

| slice | language | source | licence |
| --- | --- | --- | --- |
| en | English | `wikimedia/wikipedia`, config `20231101.en` | CC BY-SA 4.0 |
| hi | Hindi (Devanagari) | `wikimedia/wikipedia`, config `20231101.hi` | CC BY-SA 4.0 |
| bn | Bengali | `wikimedia/wikipedia`, config `20231101.bn` | CC BY-SA 4.0 |
| ta | Tamil | `wikimedia/wikipedia`, config `20231101.ta` | CC BY-SA 4.0 |
| te | Telugu | `wikimedia/wikipedia`, config `20231101.te` | CC BY-SA 4.0 |
| mr | Marathi | `wikimedia/wikipedia`, config `20231101.mr` | CC BY-SA 4.0 |
| hinglish | romanised Hindi + English | `HuggingFaceFW/fineweb-2`, config `hin_Latn` | ODC-BY 1.0 |

Rows are fetched through the Hugging Face dataset viewer
(`https://datasets-server.huggingface.co/rows`) with a fixed random seed, so
the same command rebuilds the same slices. Article titles for each training
slice are in `data/corpus/<code>.titles.txt`.

## Numbers

```json
{
  "bn": {
    "config": "20231101.bn",
    "eval_bytes": 163294,
    "eval_offset_stride": 997,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 23,
    "eval_sha256": "499b70b34af56f85631620a59652c236f900c6d90267196ab5db55e9674b5bdd",
    "train_bytes": 2604527,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 367,
    "train_sha256": "27286724e7381717ed72771528b4933eac0e1ec107e778edd6cacf5884f1c144"
  },
  "en": {
    "config": "20231101.en",
    "eval_bytes": 123007,
    "eval_offset_stride": 997,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 57,
    "eval_sha256": "e1c5c9799579c9621397342738cde0cb7478a7cc5bb83f1034f4fca8e3161c0a",
    "train_bytes": 9008972,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 2408,
    "train_sha256": "dcd62b0d41fa7cd6f5e5737d5db0642846565591c0c2aed25c032e0e7cc3a830"
  },
  "hi": {
    "config": "20231101.hi",
    "eval_bytes": 121883,
    "eval_offset_stride": 997,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 38,
    "eval_sha256": "468544ef443886275718409a92d4a740a5301872cca9e785370d5596203e0060",
    "train_bytes": 2615689,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 141,
    "train_sha256": "cd3170560a7bc9852ead3f228d8a96cb21b8af443961439ec9fb0f87d05867a2"
  },
  "hinglish": {
    "config": "hin_Latn",
    "eval_bytes": 122571,
    "eval_offset_stride": 997,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 53,
    "eval_sha256": "8bd624ea198c0aaa3273a8e974e13510b364dc22a35e6b4b94952791c38a1cae",
    "train_bytes": 2602646,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 778,
    "train_sha256": "c057a480c4424e351ee3369d0d75d6dda256e77e13ecc133942cabd4c3649b81"
  },
  "mr": {
    "config": "20231101.mr",
    "eval_bytes": 124147,
    "eval_offset_stride": 997,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 27,
    "eval_sha256": "11085a05ff4a59c9391ce520dc8969d3bfbee2a2c6ac41e793883e51d8175489",
    "train_bytes": 2629608,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 676,
    "train_sha256": "37d9ffa425a9a5a3e2d8f3f4cfbf80c0f94ee2c8059abba8ea68b1e288d18a6f"
  },
  "ta": {
    "config": "20231101.ta",
    "eval_bytes": 120590,
    "eval_offset_stride": 997,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 21,
    "eval_sha256": "edd3910bbf3f88fbec52bf8abf573a66b9e223139ec31b9fdb1f62e8d54d79d2",
    "train_bytes": 2611459,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 517,
    "train_sha256": "6d38351b8c3cdccc48b13439ffcda2538ef29a9a676cc9b17c97772a29ab5e0e"
  },
  "te": {
    "config": "20231101.te",
    "eval_bytes": 121224,
    "eval_offset_stride": 997,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 42,
    "eval_sha256": "ec7fce40e552be758cce812ec5ad9b0e45eb4aab1affa3d14d5aecc1a5fc4633",
    "train_bytes": 2603813,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 275,
    "train_sha256": "c88c69f68d4324a3352b37a00a98a6c9e909ffd6e55464e830008158d15aedee"
  }
}
```
