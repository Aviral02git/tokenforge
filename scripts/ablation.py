"""Ablate the pre-tokeniser's design decisions, one at a time.

Each variant retrains the 32,768-token model from scratch on the same corpus
with exactly one rule switched off, then measures bytes per token on the
in-domain held-out slices and on FLORES-200 devtest:

* ``released``       every rule on (the shipped model)
* ``no-joiners``     ZWJ/ZWNJ cut words, as in GPT-2 style splitting
* ``whole-numbers``  digit runs of any length stay one piece
* ``no-clusters``    combining marks split from their letter (GPT-2 style)

    python scripts/ablation.py            # about 4 minutes per variant, one core each
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VARIANTS = ["released", "no-joiners", "whole-numbers", "no-clusters"]
IN_DOMAIN = ["en", "hi", "bn", "ta", "te", "mr", "hinglish"]
FLORES = ["eng_Latn", "hin_Deva", "ben_Beng", "tam_Taml", "tel_Telu", "mar_Deva"]


def apply(variant: str) -> None:
    """Switch one rule off by patching the pre-tokeniser module in this process."""
    from tokenforge import pretokenize as pt

    if variant == "no-joiners":
        pt.JOINERS = frozenset()
    elif variant == "whole-numbers":
        pt.MAX_DIGITS = 10**9
    elif variant == "no-clusters":
        pt.is_mark = lambda ch: False  # type: ignore[assignment]


def run(variant: str) -> Dict[str, float]:
    import os

    os.environ["TOKENFORGE_NO_RUST"] = "1"  # the Rust core does not see the patch
    apply(variant)
    from tokenforge import Tokenizer
    from tokenforge.cli import _read_corpus

    if variant == "released":
        tok = Tokenizer.from_pretrained()
    else:
        tok = Tokenizer.train(_read_corpus([str(ROOT / "data" / "corpus")]), vocab_size=32768)
    out: Dict[str, float] = {}
    for code in IN_DOMAIN:
        text = (ROOT / "data" / "eval" / f"{code}.txt").read_text(encoding="utf-8")
        out[code] = len(text.encode()) / len(tok.encode(text))
    for code in FLORES:
        text = (ROOT / "data" / "flores200" / f"{code}.devtest").read_text(encoding="utf-8")
        out[code] = len(text.encode()) / len(tok.encode(text))
    digits = "Population 1,23,45,678 in 2011; ₹12,499; 3.14159; call 9876543210."
    out["digits_tokens"] = len(tok.encode(digits))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default="results/ablation.md")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = dict(zip(VARIANTS, pool.map(run, VARIANTS)))
    lines = ["# Pre-tokeniser ablation", ""]
    lines.append(
        "Each column retrains the 32,768-token model on the same 24.7 MB corpus with one rule switched "
        "off. Bytes per token, higher is better; the change against the released model is in brackets. "
        "Reproduce with `python scripts/ablation.py`."
    )
    lines.append("")
    lines.append("| text | " + " | ".join(VARIANTS) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(VARIANTS)) + " |")
    base = results["released"]
    for code in IN_DOMAIN + FLORES:
        label = code if code in IN_DOMAIN else f"FLORES {code}"
        cells = []
        for v in VARIANTS:
            val = results[v][code]
            cells.append(
                f"{val:.2f}" if v == "released" else f"{val:.2f} ({100 * (val / base[code] - 1):+.1f}%)"
            )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append(
        "| tokens for a line of numbers | "
        + " | ".join(str(int(results[v]["digits_tokens"])) for v in VARIANTS)
        + " |"
    )
    lines.append("")
    text = "\n".join(lines) + "\n"
    (ROOT / args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
