"""Train on the sample corpus, then measure compression on held-out text.

Reports bytes per token and tokens per word for each held-out slice, plus
the same counts from tiktoken's cl100k_base when that package is
installed, so the numbers have a reference point.

Run from the repository root:

    python scripts/evaluate.py
    python scripts/evaluate.py --vocab-sizes 500,1000,2000 --out results/eval_report.md
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenforge import ByteLevelBPE  # noqa: E402

SLICES = [
    ("English (held out)", "data/eval_english.txt"),
    ("Hindi (held out)", "data/eval_hindi.txt"),
    ("Hinglish (held out)", "data/eval_hinglish.txt"),
    ("Python code (held out)", "data/eval_code.py"),
    ("Training corpus (for reference)", "data/train.txt"),
]


def load_tiktoken():
    try:
        import tiktoken  # type: ignore
    except Exception:
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def measure(tokenizer, text: str):
    ids = tokenizer.encode(text)
    n_bytes = len(text.encode("utf-8"))
    words = [word for word in text.split() if word]
    return {
        "bytes": n_bytes,
        "chars": len(text),
        "tokens": len(ids),
        "bytes_per_token": n_bytes / len(ids) if ids else 0.0,
        "tokens_per_word": len(ids) / len(words) if words else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/train.txt")
    parser.add_argument("--vocab-sizes", default="500,1000,2000")
    parser.add_argument("--out", default="results/eval_report.md")
    args = parser.parse_args()

    corpus_text = (ROOT / args.corpus).read_text(encoding="utf-8")
    slices = [(name, (ROOT / path).read_text(encoding="utf-8")) for name, path in SLICES]
    reference = load_tiktoken()

    lines = ["# tokenforge evaluation", ""]
    lines.append(
        f"Training corpus: `{args.corpus}` "
        f"({len(corpus_text.encode('utf-8')):,} bytes). "
        "Every slice below except the last one is text the tokenizer never saw."
    )
    lines.append("")
    if reference is None:
        lines.append(
            "tiktoken is not installed here, so the cl100k_base column is empty. "
            "`pip install tiktoken` and rerun to fill it."
        )
        lines.append("")

    for vocab_size in [int(v) for v in args.vocab_sizes.split(",") if v.strip()]:
        started = time.perf_counter()
        tokenizer = ByteLevelBPE.train(corpus_text, vocab_size=vocab_size)
        train_seconds = time.perf_counter() - started
        print(
            f"\nvocab target {vocab_size}: {tokenizer.vocab_size} tokens, "
            f"{tokenizer.num_merges} merges, trained in {train_seconds:.1f}s"
        )

        header = (
            f"## Vocab target {vocab_size} "
            f"({tokenizer.vocab_size} tokens, {tokenizer.num_merges} merges, "
            f"trained in {train_seconds:.1f}s)\n"
        )
        lines.append(header)
        table = [
            "| slice | bytes | tokens | bytes/token | tokens/word | cl100k tokens | cl100k bytes/token |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, text in slices:
            result = measure(tokenizer, text)
            if reference is not None:
                ref_tokens = len(reference.encode(text))
                ref_bpt = result["bytes"] / ref_tokens if ref_tokens else 0.0
                ref_cells = f"{ref_tokens:,} | {ref_bpt:.2f}"
            else:
                ref_cells = "n/a | n/a"
            table.append(
                f"| {name} | {result['bytes']:,} | {result['tokens']:,} | "
                f"{result['bytes_per_token']:.2f} | {result['tokens_per_word']:.2f} | "
                f"{ref_cells} |"
            )
            print(
                f"  {name:<32} {result['tokens']:>6} tokens  "
                f"{result['bytes_per_token']:.2f} bytes/token  "
                f"{result['tokens_per_word']:.2f} tokens/word"
            )
        lines.extend(table)
        lines.append("")

    report = "\n".join(lines) + "\n"
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"\nreport written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
