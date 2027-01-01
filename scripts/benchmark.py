"""Encoding throughput: tokenforge (Python and Rust) against tiktoken and
Hugging Face ``tokenizers``, all running the *same* tokenforge-32k vocabulary.

Using one vocabulary for every engine makes this a comparison of
implementations, not of vocabularies: each engine produces the same ids
(checked before timing), so the only difference is how fast it gets there.

    python scripts/benchmark.py                  # writes results/benchmark.md
    python scripts/benchmark.py --repeat 5
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenforge import Tokenizer  # noqa: E402
from tokenforge.pretokenize import SPLIT_PATTERN  # noqa: E402
from tokenforge.tokenizer import HAVE_RUST  # noqa: E402


def load_documents() -> List[str]:
    docs: List[str] = []
    for path in sorted((ROOT / "data" / "eval").glob("*.txt")):
        docs.extend(d for d in path.read_text(encoding="utf-8").split("\n\n") if d.strip())
    return docs


def timed(fn: Callable[[], object], repeat: int) -> float:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def tiktoken_engine(tok: Tokenizer):
    try:
        import tiktoken
    except ImportError:
        return None
    ranks = {tok.token_bytes(i): i for i in range(256 + tok.num_merges)}
    return tiktoken.Encoding(
        "tokenforge-32k",
        pat_str=SPLIT_PATTERN,
        mergeable_ranks=ranks,
        special_tokens=tok.special_tokens,
    )


def hf_engine(tok: Tokenizer, directory: str):
    try:
        from tokenizers import Tokenizer as HFTokenizer
    except ImportError:
        return None
    if not hasattr(HFTokenizer, "encode"):
        return None
    tok.to_huggingface(directory)
    return HFTokenizer.from_file(str(Path(directory) / "tokenizer.json"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out", default="results/benchmark.md")
    args = parser.parse_args()

    docs = load_documents()
    joined = "\n\n".join(docs)
    n_bytes = len(joined.encode("utf-8"))
    tok = Tokenizer.from_pretrained()
    reference = [tok.encode(d) for d in docs]

    rows: List[Tuple[str, str, float, Optional[bool]]] = []

    def add(engine: str, mode: str, seconds: float, same: Optional[bool]) -> None:
        rows.append((engine, mode, n_bytes / seconds / 1e6, same))
        print(
            f"{engine:<28} {mode:<22} {n_bytes / seconds / 1e6:8.2f} MB/s  same ids: {same}", file=sys.stderr
        )

    # Pure Python: a fresh tokenizer per run measures the cold cache.
    def python_cold():
        t = Tokenizer.from_pretrained()
        t.use_rust = False
        return [t.encode(d) for d in docs]

    py = Tokenizer.from_pretrained()
    py.use_rust = False
    cold_ids = python_cold()
    add("tokenforge (Python)", "cold cache", timed(python_cold, 1), cold_ids == reference)
    py_warm = [py.encode(d) for d in docs]
    add(
        "tokenforge (Python)",
        "warm cache",
        timed(lambda: [py.encode(d) for d in docs], args.repeat),
        py_warm == reference,
    )

    if HAVE_RUST:
        rs = Tokenizer.from_pretrained()
        add(
            "tokenforge (Rust)",
            "one by one",
            timed(lambda: [rs.encode(d) for d in docs], args.repeat),
            [rs.encode(d) for d in docs] == reference,
        )
        add(
            "tokenforge (Rust)",
            f"batch, {os.cpu_count()} threads",
            timed(lambda: rs.encode_batch(docs), args.repeat),
            rs.encode_batch(docs) == reference,
        )

    enc = tiktoken_engine(tok)
    if enc is not None:
        same = [enc.encode_ordinary(d) for d in docs] == reference
        add(
            "tiktoken (same vocab)",
            "one by one",
            timed(lambda: [enc.encode_ordinary(d) for d in docs], args.repeat),
            same,
        )
        add(
            "tiktoken (same vocab)",
            f"batch, {os.cpu_count()} threads",
            timed(lambda: enc.encode_ordinary_batch(docs), args.repeat),
            same,
        )

    with tempfile.TemporaryDirectory() as tmp:
        hf = hf_engine(tok, tmp)
        if hf is not None:
            same = [e.ids for e in hf.encode_batch(docs, add_special_tokens=False)] == reference
            add(
                "HF tokenizers (same vocab)",
                "one by one",
                timed(lambda: [hf.encode(d, add_special_tokens=False) for d in docs], args.repeat),
                same,
            )
            add(
                "HF tokenizers (same vocab)",
                f"batch, {os.cpu_count()} threads",
                timed(lambda: hf.encode_batch(docs, add_special_tokens=False), args.repeat),
                same,
            )

    lines = [
        "# Encoding throughput",
        "",
        f"{len(docs):,} documents, {n_bytes / 1e6:.2f} MB, all seven held-out slices. Every engine runs the "
        "tokenforge-32k vocabulary and pre-tokenisation rule, and every engine's ids were checked against "
        f"tokenforge's before timing. Median of {args.repeat} runs on {platform.processor() or platform.machine()}, "
        f"{os.cpu_count()} logical cores, Python {platform.python_version()}. "
        "Reproduce with `python scripts/benchmark.py`.",
        "",
        "| engine | mode | MB/s | identical ids |",
        "| --- | --- | ---: | :---: |",
    ]
    for engine, mode, mbps, same in rows:
        lines.append(f"| {engine} | {mode} | {mbps:.2f} | {'yes' if same else 'NO'} |")
    lines.append("")
    text = "\n".join(lines) + "\n"
    (ROOT / args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
