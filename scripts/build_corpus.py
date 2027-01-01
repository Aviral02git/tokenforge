"""Rebuild the training corpus and the held-out slices from public sources.

Every slice in ``data/corpus`` and ``data/eval`` comes from one of two
public datasets, fetched over plain HTTP, so the numbers in the README can
be reproduced from scratch:

* Wikipedia, through the Hugging Face dataset viewer for
  ``wikimedia/wikipedia`` (snapshot 20231101). Text is CC BY-SA 4.0.
* FineWeb-2, config ``hin_Latn`` (Hugging Face, ``HuggingFaceFW/fineweb-2``),
  for romanised Hindi / Hinglish web text. Text is ODC-BY 1.0.

Training and evaluation slices are taken from disjoint offset ranges, so
no article appears in both. The script writes a source record next to the
data (``data/corpus/SOURCES.md``) with the exact URLs, byte counts, SHA-256
digests and the article titles used.

Usage:

    python scripts/build_corpus.py                 # everything
    python scripts/build_corpus.py --only hi       # one slice
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "data" / "corpus"
EVAL_DIR = ROOT / "data" / "eval"

VIEWER = "https://datasets-server.huggingface.co/rows"

# code, dataset config, training bytes, held-out bytes
WIKI = [
    ("en", "20231101.en", 9_000_000, 120_000),
    ("hi", "20231101.hi", 2_600_000, 120_000),
    ("bn", "20231101.bn", 2_600_000, 120_000),
    ("ta", "20231101.ta", 2_600_000, 120_000),
    ("te", "20231101.te", 2_600_000, 120_000),
    ("mr", "20231101.mr", 2_600_000, 120_000),
]
HINGLISH = ("hinglish", "hin_Latn", 2_600_000, 120_000)

# Offsets are drawn from the front 70% of each dataset for training and the
# last 15% for held-out text, so the two never share an article.
TRAIN_FRACTION = 0.70
EVAL_START_FRACTION = 0.85

HEADER = re.compile(r"^\s*=+.*=+\s*$")
# FineWeb-2 is unfiltered web text, and a slice of romanised Hindi web text
# carries adult stories. The corpus is committed to a public repository, so
# rows are dropped if their host or their opening text trips these markers.
BLOCK_HOST = (
    "porn",
    "sex",
    "xxx",
    "xvideo",
    "xvideos",
    "erotic",
    "adult",
    "18plus",
    "kahani",
    "story",
    "stories",
    "hotbhabhi",
    "desisex",
    "bluefilm",
)
BLOCK_WORD = (
    "chud",
    "chod",
    "lund",
    "laund",
    "randi",
    "raand",
    "bhosd",
    "bosd",
    "gaand",
    "gandu",
    "chut",
    "choot",
    "chuchi",
    "chooch",
    "boob",
    "nanga",
    "nangi",
    "nude",
    "porn",
    "xxx",
    "fuck",
    "bitch",
    "tits",
    "penis",
    "vagina",
    "orgasm",
    "muth",
    "mutthi",
    "kamasutra",
    "sex story",
    "bf story",
    "blue film",
    "kamuk",
    "vasna",
    "kamina",
    "harami",
)
MIN_ROW_CHARS = 400
REQUEST_PAUSE = 0.5  # the dataset viewer answers 429 if pushed harder


def fetch(config: str, offset: int, length: int, tries: int = 7) -> dict:
    query = urllib.parse.urlencode(
        {
            "dataset": "HuggingFaceFW/fineweb-2" if config.endswith("Latn") else "wikimedia/wikipedia",
            "config": config,
            "split": "train",
            "offset": offset,
            "length": length,
        }
    )
    url = f"{VIEWER}?{query}"
    last = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
            time.sleep(REQUEST_PAUSE)
            return payload
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 429:
                time.sleep(10 + 10 * attempt)
            else:
                time.sleep(2 + 3 * attempt)
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            time.sleep(2 + 3 * attempt)
    raise SystemExit(f"could not fetch {url}: {last}")


def clean(text: str) -> str:
    lines = [line for line in text.splitlines() if not HEADER.match(line)]
    return "\n".join(lines).strip()


def blocked(row: dict) -> bool:
    host = str(row.get("url", "")).lower()
    if any(marker in host for marker in BLOCK_HOST):
        return True
    text = str(row.get("text", "")).lower()
    return any(marker in text for marker in BLOCK_WORD)


def collect(
    config: str, wanted_bytes: int, seed: int, low: float, high: float, rng: random.Random, stride: int = 0
) -> tuple[str, List[str]]:
    """Pull rows until ``wanted_bytes`` of clean text are gathered.

    With ``stride`` set the offsets walk a fixed arithmetic sequence instead
    of drawing from ``rng``, which is how the held-out slices are picked: the
    same text comes out whatever the training size is.
    """
    total = fetch(config, 0, 1)["num_rows_total"]
    chunks: List[str] = []
    titles: List[str] = []
    size = 0
    span = int(total * (high - low))
    attempts = 0
    while size < wanted_bytes and attempts < 400:
        attempts += 1
        if stride:
            offset = int(total * low) + attempts * stride
            if offset + 100 > total:
                offset = int(total * low) + (attempts % 7) * stride
        else:
            offset = int(total * low) + rng.randrange(max(span, 1))
        payload = fetch(config, offset, 100)
        for item in payload.get("rows", []):
            row = item["row"]
            text = clean(str(row.get("text", "")))
            if len(text) < MIN_ROW_CHARS:
                continue
            if config.endswith("Latn") and blocked(row):
                continue
            chunks.append(text)
            size += len(text.encode("utf-8"))
            title = row.get("title") or row.get("url") or ""
            if title:
                titles.append(str(title))
            if size >= wanted_bytes:
                break
    return "\n\n".join(chunks), titles


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_slice(
    code: str,
    config: str,
    train_bytes: int,
    eval_bytes: int,
    record: Dict[str, object],
    eval_only: bool = False,
) -> None:
    rng = random.Random(f"tokenforge-{code}")
    if eval_only and (CORPUS_DIR / f"{code}.txt").exists():
        train_text = (CORPUS_DIR / f"{code}.txt").read_text(encoding="utf-8")
        train_titles = []
    else:
        train_text, train_titles = collect(config, train_bytes, 0, 0.0, TRAIN_FRACTION, rng)
    eval_text, eval_titles = collect(config, eval_bytes, 1, EVAL_START_FRACTION, 1.0, rng, stride=997)

    train_path = CORPUS_DIR / f"{code}.txt"
    eval_path = EVAL_DIR / f"{code}.txt"
    train_path.write_text(train_text + "\n", encoding="utf-8")
    eval_path.write_text(eval_text + "\n", encoding="utf-8")
    if train_titles:
        (CORPUS_DIR / f"{code}.titles.txt").write_text("\n".join(train_titles) + "\n", encoding="utf-8")
    previous = record.get(code) or {}
    if eval_only and previous:
        train_rows = previous.get("train_rows", 0)
    else:
        train_rows = len(train_titles)
    record[code] = {
        "config": config,
        "train_bytes": len((train_text + "\n").encode("utf-8")),
        "eval_bytes": len((eval_text + "\n").encode("utf-8")),
        "train_sha256": sha256((train_text + "\n").encode("utf-8")),
        "eval_sha256": sha256((eval_text + "\n").encode("utf-8")),
        "train_rows": train_rows,
        "eval_rows": len(eval_titles),
        "train_offsets": [0.0, TRAIN_FRACTION],
        "eval_offsets": [EVAL_START_FRACTION, 1.0],
        "eval_offset_stride": 997,
    }
    print(
        f"{code:>9}  train {record[code]['train_bytes']:>9,} B  "
        f"eval {record[code]['eval_bytes']:>7,} B  "
        f"rows {record[code]['train_rows']:>4} / {record[code]['eval_rows']}",
        file=sys.stderr,
    )


SOURCES_HEADER = """# Corpus sources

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

"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="one slice code, e.g. hi")
    parser.add_argument("--eval-only", action="store_true", help="rebuild just the held-out slice")
    args = parser.parse_args()

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    sources_path = CORPUS_DIR / "SOURCES.md"
    record: Dict[str, object] = {}
    if sources_path.exists():
        match = re.search(r"```json\n(.*?)```", sources_path.read_text(encoding="utf-8"), re.S)
        if match:
            record = json.loads(match.group(1))

    for code, config, train_bytes, eval_bytes in WIKI + [HINGLISH]:
        if args.only and code != args.only:
            continue
        write_slice(code, config, train_bytes, eval_bytes, record, args.eval_only)
        sources_path.write_text(
            SOURCES_HEADER + "```json\n" + json.dumps(record, indent=2, sort_keys=True) + "\n```\n",
            encoding="utf-8",
        )

    total = sum(int(v["train_bytes"]) for v in record.values())  # type: ignore[index]
    print(f"total training bytes: {total:,}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
