"""Measure tokenforge against real tokenizers, in-domain and out-of-domain.

Three views, all written to ``results/eval_report.md``:

1. **In-domain held-out text** (``data/eval``): the same sources as training,
   different offsets. Bytes per token and tokens per word per language.
2. **Out-of-domain, professionally translated text** (FLORES-200 devtest,
   ``data/flores200``): 1,012 sentences translated from the same English
   originals into every language. Because the content is identical, the
   ratio ``tokens(language) / tokens(English)`` is the *tokenization premium*
   a speaker of that language pays for the same meaning.
3. **Languages the model never saw** (Gujarati, Kannada, Malayalam, Punjabi,
   Odia, Urdu, Assamese), to show where a 7-language vocabulary stops helping.

Baselines load from whatever is available. ``cl100k_base`` (GPT-4) and
``o200k_base`` (GPT-4o) come from ``tiktoken``; set ``TIKTOKEN_CACHE_DIR`` or
put the files in ``.tiktoken-cache/`` to run offline. Gemma 2, Llama 3,
Qwen2.5 and mT5 come from the Hugging Face Hub. ``gpt2-bpe-32k`` and
``unigram-32k`` are trained on tokenforge's own corpus by
``scripts/lm_experiment.py`` and, when present, isolate the algorithm from
the data. A baseline that cannot load is listed as missing; nothing is
estimated.

    python scripts/evaluate.py
"""

from __future__ import annotations

import argparse
import os
import sys
import unicodedata
from pathlib import Path
from typing import Callable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenforge import Tokenizer  # noqa: E402

Encode = Callable[[str], List[int]]

IN_DOMAIN: List[Tuple[str, str]] = [
    ("English", "en"),
    ("Hindi", "hi"),
    ("Bengali", "bn"),
    ("Tamil", "ta"),
    ("Telugu", "te"),
    ("Marathi", "mr"),
    ("Hinglish (romanised)", "hinglish"),
]

FLORES_TRAINED: List[Tuple[str, str]] = [
    ("English", "eng_Latn"),
    ("Hindi", "hin_Deva"),
    ("Bengali", "ben_Beng"),
    ("Tamil", "tam_Taml"),
    ("Telugu", "tel_Telu"),
    ("Marathi", "mar_Deva"),
]
FLORES_UNSEEN: List[Tuple[str, str]] = [
    ("Gujarati", "guj_Gujr"),
    ("Kannada", "kan_Knda"),
    ("Malayalam", "mal_Mlym"),
    ("Punjabi", "pan_Guru"),
    ("Odia", "ory_Orya"),
    ("Urdu", "urd_Arab"),
    ("Assamese", "asm_Beng"),
]


class Baseline:
    def __init__(self, name: str, vocab_size: int, encode: Encode, source: str) -> None:
        self.name = name
        self.vocab_size = vocab_size
        self.encode = encode
        self.source = source


def _tiktoken(name: str, label: str) -> Optional[Baseline]:
    local = ROOT / ".tiktoken-cache"
    if "TIKTOKEN_CACHE_DIR" not in os.environ and local.is_dir():
        os.environ["TIKTOKEN_CACHE_DIR"] = str(local)
    try:
        import tiktoken

        enc = tiktoken.get_encoding(name)
    except Exception:
        return None
    return Baseline(label, enc.n_vocab, enc.encode_ordinary, f"tiktoken {name}")


def _hf_tokenizers(name: str, repo: str, filename: str) -> Optional[Baseline]:
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer as HFTokenizer

        path = hf_hub_download(repo, filename, cache_dir=str(ROOT / ".hf-cache"))
        tok = HFTokenizer.from_file(path)
    except Exception:
        return None
    return Baseline(
        name,
        tok.get_vocab_size(),
        lambda t: tok.encode(t, add_special_tokens=False).ids,
        f"{repo}/{filename}",
    )


def _hf_sentencepiece(name: str, repo: str, filename: str) -> Optional[Baseline]:
    try:
        import sentencepiece as spm
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo, filename, cache_dir=str(ROOT / ".hf-cache"))
        sp = spm.SentencePieceProcessor(model_file=path)
    except Exception:
        return None
    return Baseline(name, sp.vocab_size(), lambda t: sp.encode(t, out_type=int), f"{repo}/{filename}")


def _same_corpus() -> List[Baseline]:
    """Tokenizers trained on tokenforge's corpus by scripts/lm_experiment.py."""
    out: List[Baseline] = []
    work = ROOT / "results" / "lm_work"
    try:
        from tokenizers import Tokenizer as HFTokenizer

        path = work / "gpt2-bpe-32k.json"
        if path.exists() and hasattr(HFTokenizer, "encode"):
            tok = HFTokenizer.from_file(str(path))
            out.append(
                Baseline(
                    "GPT-2 BPE, same corpus",
                    tok.get_vocab_size(),
                    lambda t: tok.encode(t, add_special_tokens=False).ids,
                    str(path.relative_to(ROOT)),
                )
            )
    except ImportError:
        pass
    try:
        import sentencepiece as spm

        path = work / "unigram-32k.model"
        if path.exists():
            sp = spm.SentencePieceProcessor(model_file=str(path))
            out.append(
                Baseline(
                    "Unigram, same corpus",
                    sp.vocab_size(),
                    lambda t: sp.encode(t, out_type=int),
                    str(path.relative_to(ROOT)),
                )
            )
    except ImportError:
        pass
    return out


def load_baselines() -> Tuple[List[Baseline], List[str]]:
    found: List[Baseline] = []
    missing: List[str] = []
    for name, label in [("cl100k_base", "cl100k_base (GPT-4)"), ("o200k_base", "o200k_base (GPT-4o)")]:
        b = _tiktoken(name, label)
        if b:
            found.append(b)
        else:
            missing.append(f"{label}: tiktoken or its encoding file is not available")
    for name, loader, repo, filename in [
        ("Gemma 2", _hf_sentencepiece, "unsloth/gemma-2-2b", "tokenizer.model"),
        ("Llama 3", _hf_tokenizers, "unsloth/llama-3-8b", "tokenizer.json"),
        ("Qwen2.5", _hf_tokenizers, "Qwen/Qwen2.5-0.5B", "tokenizer.json"),
        ("mT5", _hf_sentencepiece, "google/mt5-small", "spiece.model"),
    ]:
        b = loader(name, repo, filename)
        if b:
            found.append(b)
        else:
            missing.append(f"{name}: could not load {repo}/{filename} (needs the Hugging Face Hub)")
    found.extend(_same_corpus())
    return found, missing


def n_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def table(header: List[str], rows: List[List[str]]) -> List[str]:
    lines = ["| " + " | ".join(header) + " |", "| --- | " + " | ".join(["---:"] * (len(header) - 1)) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines + [""]


def bold_best(values: List[float], higher_is_better: bool, fmt: str = "{:.2f}") -> List[str]:
    best = max(values) if higher_is_better else min(values)
    return [f"**{fmt.format(v)}**" if v == best else fmt.format(v) for v in values]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="tokenforge/data/tokenforge-32k.json")
    parser.add_argument("--out", default="results/eval_report.md")
    args = parser.parse_args()

    tok = Tokenizer.load(ROOT / args.model)
    raw = Tokenizer.load(ROOT / args.model)
    raw.normalization = None
    baselines, missing = load_baselines()
    engines: List[Tuple[str, Encode]] = [("tokenforge 32k", tok.encode)] + [
        (b.name, b.encode) for b in baselines
    ]
    names = [n for n, _ in engines]
    vocab = {"tokenforge 32k": tok.vocab_size, **{b.name: b.vocab_size for b in baselines}}
    header_names = [f"{n} ({vocab[n]:,})" for n in names]

    lines: List[str] = ["# tokenforge evaluation", ""]
    lines.append(
        f"Model `{args.model}`: {tok.vocab_size:,} tokens ({tok.num_merges:,} merges, "
        f"{len(tok.special_tokens)} special tokens), normalisation {tok.normalization}. "
        "Reproduce with `python scripts/evaluate.py`."
    )
    lines.append("")

    # ------------------------------------------------ 1. in-domain held-out
    lines += ["## 1. In-domain held-out text: bytes per token (higher is better)", ""]
    lines.append(
        "About 120 KB per language from the same sources as training (Wikipedia, FineWeb-2 for "
        "Hinglish), taken from offsets training never saw."
    )
    lines.append("")
    rows, tpw_rows, roundtrip_ok = [], [], True
    for label, code in IN_DOMAIN:
        text = (ROOT / "data" / "eval" / f"{code}.txt").read_text(encoding="utf-8")
        roundtrip_ok &= tok.decode(tok.encode(text)) == text
        counts = [len(enc(text)) for _, enc in engines]
        rows.append([label] + bold_best([n_bytes(text) / c for c in counts], True))
        words = len(text.split())
        tpw_rows.append([label] + bold_best([c / words for c in counts], False))
        print(
            f"in-domain {label:<22} " + "  ".join(f"{n_bytes(text) / c:.2f}" for c in counts), file=sys.stderr
        )
    lines += table(["slice"] + header_names, rows)
    lines += ["### Tokens per word (lower is better)", ""]
    lines += table(["slice"] + names, tpw_rows)

    # ------------------------------------------ 2. FLORES, trained languages
    def flores(code: str) -> str:
        return (ROOT / "data" / "flores200" / f"{code}.devtest").read_text(encoding="utf-8")

    english = flores("eng_Latn")
    eng_counts = [len(enc(english)) for _, enc in engines]

    def flores_block(title: str, langs: List[Tuple[str, str]], intro: str) -> None:
        nonlocal lines
        lines += [title, "", intro, ""]
        bpt_rows, prem_rows = [], []
        for label, code in langs:
            text = flores(code)
            counts = [len(enc(text)) for _, enc in engines]
            bpt_rows.append([label] + bold_best([n_bytes(text) / c for c in counts], True))
            prem_rows.append(
                [label] + bold_best([c / e for c, e in zip(counts, eng_counts)], False, "{:.2f}x")
            )
            print(
                f"flores {label:<10} " + "  ".join(f"{c / e:.2f}x" for c, e in zip(counts, eng_counts)),
                file=sys.stderr,
            )
        lines += ["Bytes per token (higher is better):", ""]
        lines += table(["language"] + header_names, bpt_rows)
        lines += [
            "Tokenization premium, tokens for the language divided by tokens for the same 1,012 "
            "sentences in English under the same tokenizer (1.00x is parity, lower is better):",
            "",
        ]
        lines += table(["language"] + names, prem_rows)

    flores_block(
        "## 2. Out-of-domain: FLORES-200 devtest, the six trained scripts",
        FLORES_TRAINED,
        "FLORES-200 is 1,012 sentences from WikiNews, WikiJunior and WikiVoyage, translated by "
        "professionals from the same English originals. None of it is in the training corpus, and "
        "the register (news, travel, children's encyclopaedia) differs from the Wikipedia articles "
        "tokenforge was trained on.",
    )
    flores_block(
        "## 3. Languages tokenforge was not trained on (FLORES-200 devtest)",
        FLORES_UNSEEN,
        "Seven scheduled Indian languages outside the training corpus. Byte-level BPE still "
        "encodes them losslessly, but a vocabulary that never saw a script can only spend bytes on "
        "it; Assamese is the exception that shares the Bengali script. This is where the next "
        "version's corpus has to grow.",
    )

    # --------------------------------------------- normalisation on FLORES
    lines += ["## 4. Why NFC matters on real text", ""]
    nf_rows = []
    for label, code in FLORES_TRAINED[1:]:
        text = flores(code)
        nfc_share = sum(1 for line in text.splitlines() if unicodedata.is_normalized("NFC", line))
        with_nfc, without = len(tok.encode(text)), len(raw.encode(text))
        nf_rows.append(
            [
                label,
                f"{100 - 100 * nfc_share / len(text.splitlines()):.1f}%",
                f"{without:,}",
                f"{with_nfc:,}",
                f"{100 * (without - with_nfc) / without:+.2f}%",
            ]
        )
    lines.append(
        "Share of FLORES sentences that are *not* already in NFC, and what normalising them saves. "
        "Wikipedia training text is NFC, so un-normalised input meets a vocabulary that has never "
        "seen its byte sequences."
    )
    lines.append("")
    lines += table(["language", "not NFC", "tokens, raw", "tokens, NFC", "saved"], nf_rows)

    # ---------------------------------------------------- round trip + notes
    lines += ["## Round trip", ""]
    lines.append(
        "`decode(encode(text)) == text` on every in-domain slice: "
        + ("**exact**." if roundtrip_ok else "**FAILED**.")
    )
    lines += ["", "## Baselines", ""]
    for b in baselines:
        lines.append(f"- {b.name}, {b.vocab_size:,} tokens, from `{b.source}`")
    for note in missing:
        lines.append(f"- not available in this run: {note}")
    lines.append("")

    report = "\n".join(lines) + "\n"
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
