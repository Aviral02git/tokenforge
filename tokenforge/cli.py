"""Command line interface: train, encode, decode, info, export-hf."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .tokenizer import DEFAULT_MODEL, DEFAULT_SPECIAL_TOKENS, ByteLevelBPE


def _load_model(args) -> ByteLevelBPE:
    """Load ``--model``, or the bundled model when no path is given."""
    if getattr(args, "model", None):
        return ByteLevelBPE.load(args.model)
    print(f"using the bundled {DEFAULT_MODEL} model", file=sys.stderr)
    return ByteLevelBPE.from_pretrained()


def _read_text(args) -> str:
    if getattr(args, "text_file", None):
        return Path(args.text_file).read_text(encoding="utf-8")
    if getattr(args, "text", None) is not None:
        return args.text
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("pass --text, --text-file, or pipe text on stdin")


def _read_corpus(paths) -> str:
    """Concatenate every corpus file given, expanding directories."""
    files = []
    for entry in paths:
        path = Path(entry)
        if path.is_dir():
            files.extend(
                sorted(child for child in path.glob("*.txt") if not child.name.endswith(".titles.txt"))
            )
        else:
            files.append(path)
    if not files:
        raise SystemExit(f"no corpus files found in {paths}")
    chunks = []
    for path in files:
        chunks.append(path.read_text(encoding="utf-8"))
        print(f"  {path} ({path.stat().st_size:,} bytes)", file=sys.stderr)
    return "\n".join(chunks)


def cmd_train(args) -> int:
    corpus = _read_corpus(args.corpus)
    print(
        f"training on {len(corpus.encode('utf-8')):,} bytes "
        f"({len(corpus):,} characters), target vocab {args.vocab_size:,}",
        file=sys.stderr,
    )
    tokenizer = ByteLevelBPE.train(
        corpus,
        vocab_size=args.vocab_size,
        min_pair_count=args.min_pair_count,
        log=lambda message: print(message, file=sys.stderr),
        special_tokens=args.special_tokens,
        normalization=None if args.normalization == "none" else args.normalization,
    )
    tokenizer.save(args.out)
    meta = tokenizer.meta
    print(
        f"done: {tokenizer.vocab_size:,} tokens, {tokenizer.num_merges:,} merges, "
        f"{meta.get('train_seconds', 0)}s",
        file=sys.stderr,
    )
    print(f"saved {args.out}", file=sys.stderr)
    return 0


def cmd_encode(args) -> int:
    tokenizer = _load_model(args)
    text = _read_text(args)
    ids = tokenizer.encode(text, allowed_special="all" if args.allow_special else "none")
    if args.json:
        print(json.dumps({"ids": ids, "count": len(ids)}))
        return 0
    if args.show_tokens:
        for token_id in ids:
            print(f"{token_id:>6}  {tokenizer.token_display(token_id)!r}")
        sys.stdout.flush()
        print(f"# {len(ids)} tokens", file=sys.stderr)
        return 0
    print(" ".join(str(token_id) for token_id in ids))
    return 0


def cmd_decode(args) -> int:
    tokenizer = _load_model(args)
    if args.ids_file:
        raw = Path(args.ids_file).read_text(encoding="utf-8")
    elif args.ids is not None:
        raw = args.ids
    else:
        raw = sys.stdin.read()
    ids = [int(part) for part in raw.replace(",", " ").split()]
    sys.stdout.write(tokenizer.decode(ids))
    return 0


def cmd_export_hf(args) -> int:
    tokenizer = _load_model(args)
    out = tokenizer.to_huggingface(args.out)
    print(f"wrote Hugging Face tokenizer files to {out}", file=sys.stderr)
    return 0


def cmd_info(args) -> int:
    tokenizer = _load_model(args)
    meta = tokenizer.meta
    print(f"vocab size     {tokenizer.vocab_size:,}")
    print(f"merges         {tokenizer.num_merges:,}")
    print(f"normalization  {tokenizer.normalization or 'none'}")
    print(f"special tokens {tokenizer.special_tokens}")
    if meta:
        print(f"corpus bytes   {meta.get('corpus_bytes', 0):,}")
        print(f"unique pieces  {meta.get('unique_pieces', 0):,}")
        before = int(meta.get("tokens_before_merges") or 0)  # type: ignore[call-overload]
        after = int(meta.get("tokens_after_merges") or 0)  # type: ignore[call-overload]
        if before and after:
            print(f"tokens before  {before:,}")
            print(f"tokens after   {after:,}")
            print(f"compression    {before / after:.2f}x on the training corpus")
        print(f"train seconds  {meta.get('train_seconds', 0)}")
    specials = set(tokenizer.special_tokens.values())
    longest = sorted(
        (i for i in range(256, tokenizer.vocab_size) if i not in specials),
        key=lambda i: -len(tokenizer.token_bytes(i)),
    )
    print(f"\nlongest {args.top} tokens:")
    for token_id in longest[: args.top]:
        raw = tokenizer.token_bytes(token_id)
        print(f"  {token_id:>6}  {len(raw):>2} bytes  {raw.decode('utf-8', errors='replace')!r}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokenforge",
        description="Train and use a byte-level BPE tokenizer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="learn a merge table from a corpus file")
    p_train.add_argument(
        "--corpus",
        required=True,
        nargs="+",
        help="UTF-8 text file(s) or a directory of .txt files to train on",
    )
    p_train.add_argument("--vocab-size", type=int, default=2000, help="total tokens, bytes included")
    p_train.add_argument(
        "--min-pair-count", type=int, default=2, help="stop when the best pair is rarer than this"
    )
    p_train.add_argument("--out", required=True, help="where to write the merge table (JSON)")
    p_train.add_argument(
        "--special-tokens",
        nargs="*",
        default=list(DEFAULT_SPECIAL_TOKENS),
        help="special tokens to reserve at the end of the vocabulary",
    )
    p_train.add_argument(
        "--normalization",
        default="NFC",
        choices=["NFC", "NFKC", "none"],
        help="Unicode normalisation applied before training and encoding",
    )
    p_train.set_defaults(func=cmd_train)

    p_encode = sub.add_parser("encode", help="turn text into token ids")
    p_encode.add_argument("--model", help="merge table saved by train (default: the bundled model)")
    p_encode.add_argument("--text", help="text to encode")
    p_encode.add_argument("--text-file", help="file to encode")
    p_encode.add_argument("--show-tokens", action="store_true", help="print one token per line")
    p_encode.add_argument("--json", action="store_true", help="print ids as JSON")
    p_encode.add_argument(
        "--allow-special",
        action="store_true",
        help="turn special-token strings in the text into their ids",
    )
    p_encode.set_defaults(func=cmd_encode)

    p_decode = sub.add_parser("decode", help="turn token ids back into text")
    p_decode.add_argument("--model", help="merge table saved by train (default: the bundled model)")
    p_decode.add_argument("--ids", help="space or comma separated token ids")
    p_decode.add_argument("--ids-file", help="file of token ids")
    p_decode.set_defaults(func=cmd_decode)

    p_hf = sub.add_parser("export-hf", help="write tokenizer.json for Hugging Face transformers")
    p_hf.add_argument("--model", help="merge table saved by train (default: the bundled model)")
    p_hf.add_argument("--out", required=True, help="directory to write tokenizer.json and configs into")
    p_hf.set_defaults(func=cmd_export_hf)

    p_info = sub.add_parser("info", help="show what is inside a merge table")
    p_info.add_argument("--model", help="merge table saved by train (default: the bundled model)")
    p_info.add_argument("--top", type=int, default=10, help="how many longest tokens to list")
    p_info.set_defaults(func=cmd_info)
    return parser


def _utf8_streams() -> None:
    """Read and write UTF-8 whatever the console's code page.

    On Windows the default console encoding is a legacy code page such as
    cp1252, which cannot print Devanagari, Bengali or Tamil and would crash
    ``decode`` and ``info``.
    """
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):  # pragma: no cover - detached or odd streams
                pass


def main(argv=None) -> int:
    _utf8_streams()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
