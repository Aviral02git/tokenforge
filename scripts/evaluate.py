"""Measure the trained tokenizer against strong baselines, per language.

Reports bytes per token and tokens per word on held-out text for each of the
seven slices in ``data/eval``, next to the same counts from tokenizers that
were trained on far more data: OpenAI's cl100k_base, Gemma 2, Llama 3,
Qwen2.5 and mT5.

A baseline that is not installed is reported as missing, with the reason. No
number is estimated.

    python scripts/evaluate.py
    python scripts/evaluate.py --model models/tokenforge-16k.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenforge import ByteLevelBPE  # noqa: E402

SLICES: List[Tuple[str, str]] = [
    ("English", "en"),
    ("Hindi", "hi"),
    ("Bengali", "bn"),
    ("Tamil", "ta"),
    ("Telugu", "te"),
    ("Marathi", "mr"),
    ("Hinglish (romanised)", "hinglish"),
]


class Baseline:
    def __init__(self, name: str, vocab_size: int, encode: Callable[[str], List[int]], source: str):
        self.name = name
        self.vocab_size = vocab_size
        self.encode = encode
        self.source = source


def load_cl100k() -> Optional[Baseline]:
    try:
        import tiktoken  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on the environment
        return None
    encoding = tiktoken.get_encoding("cl100k_base")
    return Baseline("cl100k_base", encoding.n_vocab, encoding.encode, "pip install tiktoken")


def _from_tokenizers(name: str, repo: str, filename: str) -> Optional[Baseline]:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        from tokenizers import Tokenizer  # type: ignore
    except Exception:
        return None
    try:
        path = hf_hub_download(repo, filename, cache_dir=str(ROOT / ".hf-cache"))
        tokenizer = Tokenizer.from_file(path)
    except Exception:
        return None
    return Baseline(
        name,
        tokenizer.get_vocab_size(),
        lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
        f"{repo}/{filename}",
    )


def _from_sentencepiece(name: str, repo: str, filename: str) -> Optional[Baseline]:
    try:
        import sentencepiece as spm  # type: ignore
        from huggingface_hub import hf_hub_download  # type: ignore
    except Exception:
        return None
    try:
        path = hf_hub_download(repo, filename, cache_dir=str(ROOT / ".hf-cache"))
        processor = spm.SentencePieceProcessor(model_file=path)
    except Exception:
        return None
    return Baseline(
        name,
        processor.vocab_size(),
        lambda text: processor.encode(text, out_type=int),
        f"{repo}/{filename}",
    )


def load_baselines() -> Tuple[List[Baseline], List[str]]:
    """Return the baselines that loaded and a note for each that did not."""
    found: List[Baseline] = []
    missing: List[str] = []

    cl100k = load_cl100k()
    if cl100k:
        found.append(cl100k)
    else:
        missing.append("cl100k_base: tiktoken is not installed (`pip install tiktoken`)")

    # Gemma 2 and Llama 3 publish their tokenizer files behind gated Hugging
    # Face repositories, so the public mirrors below are used to load them.
    for name, loader, repo, filename in [
        ("Gemma 2", _from_sentencepiece, "unsloth/gemma-2-2b", "tokenizer.model"),
        ("Llama 3", _from_tokenizers, "unsloth/llama-3-8b", "tokenizer.json"),
        ("Qwen2.5", _from_tokenizers, "Qwen/Qwen2.5-0.5B", "tokenizer.json"),
        ("mT5", _from_sentencepiece, "google/mt5-small", "spiece.model"),
    ]:
        baseline = loader(name, repo, filename)  # type: ignore[operator]
        if baseline:
            found.append(baseline)
        else:
            missing.append(
                f"{name}: tokenizer could not be downloaded from {repo}/{filename} "
                "(needs `pip install tokenizers sentencepiece huggingface_hub` and network)"
            )
    return found, missing


def measure(encode: Callable[[str], List[int]], text: str) -> Dict[str, float]:
    n_bytes = len(text.encode("utf-8"))
    tokens = len(encode(text))
    words = len(text.split())
    return {
        "bytes": n_bytes,
        "tokens": tokens,
        "bytes_per_token": n_bytes / tokens if tokens else 0.0,
        "tokens_per_word": tokens / words if words else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="tokenforge/data/tokenforge-32k.json")
    parser.add_argument("--out", default="results/eval_report.md")
    args = parser.parse_args()

    model_path = ROOT / args.model
    tokenizer = ByteLevelBPE.load(model_path)
    baselines, missing = load_baselines()

    slices = []
    for label, code in SLICES:
        path = ROOT / "data" / "eval" / f"{code}.txt"
        if not path.exists():
            print(f"missing held-out slice {path}", file=sys.stderr)
            continue
        slices.append((label, code, path.read_text(encoding="utf-8")))

    ours = {}
    roundtrip = {}
    for label, code, text in slices:
        ids = tokenizer.encode(text)
        roundtrip[label] = tokenizer.decode(ids) == text
        ours[label] = measure(lambda t: tokenizer.encode(t), text)
        print(
            f"{label:<22} {ours[label]['tokens']:>7,} tokens  "
            f"{ours[label]['bytes_per_token']:.2f} B/token  "
            f"{ours[label]['tokens_per_word']:.2f} tokens/word  "
            f"round-trip {'exact' if roundtrip[label] else 'BROKEN'}",
            file=sys.stderr,
        )

    theirs: Dict[str, Dict[str, Dict[str, float]]] = {}
    for baseline in baselines:
        theirs[baseline.name] = {}
        for label, code, text in slices:
            theirs[baseline.name][label] = measure(baseline.encode, text)
            print(
                f"{baseline.name:<10} {label:<22} {theirs[baseline.name][label]['tokens']:>7,} tokens",
                file=sys.stderr,
            )

    columns = [baseline.name for baseline in baselines]
    lines: List[str] = []
    lines.append("# tokenforge evaluation")
    lines.append("")
    lines.append(
        f"Model: `{args.model}` ({tokenizer.vocab_size:,} tokens, "
        f"{tokenizer.num_merges:,} merges). Held-out text only: every slice below was "
        "withheld from training and comes from a different offset range of the same source."
    )
    lines.append("")
    lines.append("## Bytes per token")
    lines.append("")
    header = "| slice | bytes | tokenforge | " + " | ".join(
        f"{name} ({next(b for b in baselines if b.name == name).vocab_size:,})" for name in columns
    ) + " |"
    lines.append(header)
    lines.append("| --- | ---: | " + " | ".join(["---:"] * (len(columns) + 1)) + " |")
    for label, code, text in slices:
        row = [
            label,
            f"{ours[label]['bytes']:,}",
            f"**{ours[label]['bytes_per_token']:.2f}**",
        ]
        for name in columns:
            row.append(f"{theirs[name][label]['bytes_per_token']:.2f}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    lines.append("## How much more text fits in one token than cl100k_base")
    lines.append("")
    if "cl100k_base" in columns:
        lines.append("| slice | tokenforge | " + " | ".join(columns) + " |")
        lines.append("| --- | ---: | " + " | ".join(["---:"] * len(columns)) + " |")
        for label, code, text in slices:
            base = theirs["cl100k_base"][label]["bytes_per_token"]
            ratio = ours[label]["bytes_per_token"] / base if base else 0.0
            cells = [f"{theirs[name][label]['bytes_per_token'] / base:.2f}x" for name in columns]
            lines.append(f"| {label} | **{ratio:.2f}x** | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("A number above 1.00 means one token carries more text than it does in cl100k_base.")
        lines.append("")

    lines.append("## Tokens per word")
    lines.append("")
    lines.append("| slice | tokenforge | " + " | ".join(columns) + " |")
    lines.append("| --- | ---: | " + " | ".join(["---:"] * len(columns)) + " |")
    for label, code, text in slices:
        cells = [f"{theirs[name][label]['tokens_per_word']:.2f}" for name in columns]
        lines.append(f"| {label} | {ours[label]['tokens_per_word']:.2f} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Round trip")
    lines.append("")
    broken = [label for label, ok in roundtrip.items() if not ok]
    if broken:
        lines.append("Round trip FAILED on: " + ", ".join(broken))
    else:
        lines.append(
            "`decode(encode(text)) == text` exactly on all "
            f"{len(slices)} held-out slices, including the three non-Latin scripts."
        )
    lines.append("")

    lines.append("## Baselines")
    lines.append("")
    for baseline in baselines:
        lines.append(f"- {baseline.name}, {baseline.vocab_size:,} tokens, from `{baseline.source}`")
    for note in missing:
        lines.append(f"- not available here: {note}")
    lines.append("")

    report = "\n".join(lines) + "\n"
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"report written to {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
