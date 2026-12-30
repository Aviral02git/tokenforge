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
    "eval_bytes": 121976,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 26,
    "eval_sha256": "6a4216ba981899e4ece2c4ffba4e113016b4c51785ee0bbfbd07e9953b7cbdd5",
    "train_bytes": 2604526,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 367,
    "train_sha256": "4ff03b75e2409b8f5f272e6ee3ecd21b5164b1bf5ad50407fcb273214d11c16c"
  },
  "en": {
    "config": "20231101.en",
    "eval_bytes": 126360,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 34,
    "eval_sha256": "f73aea73049405cb1e549d8a656ecdaae7854f8b063fd48602dd8b560ca64cd4",
    "train_bytes": 4603196,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 999,
    "train_sha256": "3a2fa92b3e2f066d1d6b062d7930770fb27762236fd4049b4e14c4b28e739745"
  },
  "hi": {
    "config": "20231101.hi",
    "eval_bytes": 120888,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 42,
    "eval_sha256": "f287b3d4ea86af958948297505f6b95182b8bd6c95bdac958d6004274226795b",
    "train_bytes": 2615688,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 141,
    "train_sha256": "cf0595c425c79857f2a78dcb31e6bb73b4576508d3e884a5198c8d7d99eb1279"
  },
  "hinglish": {
    "config": "hin_Latn",
    "eval_bytes": 120245,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 38,
    "eval_sha256": "05afd6ce8b69a21aea9208ddd22319b146883c1c790c9afaef3dfffb1195fca9",
    "train_bytes": 2602645,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 778,
    "train_sha256": "05d95b2a9cd9a1117177e004c8c03cf759eff99ecd91d684e42fa50e8846541b"
  },
  "mr": {
    "config": "20231101.mr",
    "eval_bytes": 120309,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 43,
    "eval_sha256": "217cbe1571ac739dd3f45da2cc2aa24da9aba7dd41033af0e717cbc0305a4996",
    "train_bytes": 2629607,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 676,
    "train_sha256": "797c473357b6bdef48ef3d8bd0d61f11bcb0e0021aaa9c5595dc7fd999c9b4bf"
  },
  "ta": {
    "config": "20231101.ta",
    "eval_bytes": 120757,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 24,
    "eval_sha256": "b9ffeb2ac58c80c7b347409fa498848babe28c31ada11dde9f68762f90ff3fe6",
    "train_bytes": 2611458,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 517,
    "train_sha256": "c91187f8dff4bd462b9531ebf9942944c672437cb3bb0ce43a1744bf11e429b2"
  },
  "te": {
    "config": "20231101.te",
    "eval_bytes": 132680,
    "eval_offsets": [
      0.85,
      1.0
    ],
    "eval_rows": 32,
    "eval_sha256": "d92c1f119ac80ebd137e76b6734ded4ac850e95a9d506f3f69d2603ffaaa3f8c",
    "train_bytes": 2603812,
    "train_offsets": [
      0.0,
      0.7
    ],
    "train_rows": 275,
    "train_sha256": "c31bfefb28c2d5ddced258bb7a4e41f66e62b2d4c7e30b00838935ab5f9907f5"
  }
}
```
