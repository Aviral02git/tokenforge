"""Upload the released tokenizer to the Hugging Face Hub.

Exports ``tokenizer.json`` and its configs, writes a model card, and uploads
them, so anyone can run::

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("<your-user>/tokenforge-32k")

Needs ``pip install huggingface_hub`` and ``huggingface-cli login`` (or
HF_TOKEN) first.

    python scripts/push_to_hub.py --repo <your-user>/tokenforge-32k
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenforge import Tokenizer  # noqa: E402

CARD = """---
license: mit
language: [en, hi, bn, ta, te, mr]
tags: [tokenizer, bpe, indic, hinglish]
library_name: transformers
---

# tokenforge-32k

A 32,768-token byte-level BPE tokenizer for English, Hindi, Bengali, Tamil,
Telugu, Marathi and Hinglish, with an Indic-aware pre-tokeniser (vowel signs
and zero-width joiners stay attached to their letters, digits in groups of
three) and NFC normalisation. Built from scratch in
[tokenforge](https://github.com/Aviral02git/tokenforge); this export gives
identical ids to the tokenforge package, checked on every held-out slice.

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
tok("नमस्ते दुनिया, yaar ye kaam ho gya")
```

On FLORES-200 devtest, the same 1,012 sentences cost this many times the
English tokens (lower is better):

| language | tokenforge 32k | GPT-4o (o200k) | GPT-4 (cl100k) |
| --- | ---: | ---: | ---: |
{parity}

Special tokens: `<|endoftext|>` (BOS/EOS), `<|pad|>`, `<|im_start|>`,
`<|im_end|>` with a ChatML chat template. Not trained on Gujarati, Kannada,
Malayalam, Punjabi, Odia or Urdu, which fall back to bytes. Full evaluation,
including the languages it loses on, in the repository.

Training data: Wikipedia (CC BY-SA 4.0) and FineWeb-2 `hin_Latn` (ODC-BY 1.0);
see `data/corpus/SOURCES.md` in the repository for attribution.
"""


def parity_rows() -> str:
    report = (ROOT / "results" / "eval_report.md").read_text(encoding="utf-8")
    section = report.split("## 2.")[1].split("## 3.")[0]
    table = section.split("Tokenization premium")[1]
    rows = []
    for line in table.splitlines():
        cells = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
        if len(cells) >= 4 and cells[0] not in ("language", "---", "English"):
            rows.append(f"| {cells[0]} | {cells[1]} | {cells[3]} | {cells[2]} |")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo", required=True, help="e.g. your-user/tokenforge-32k")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    from huggingface_hub import HfApi

    tok = Tokenizer.from_pretrained()
    with tempfile.TemporaryDirectory() as tmp:
        out = tok.to_huggingface(tmp)
        (out / "README.md").write_text(CARD.format(repo=args.repo, parity=parity_rows()), encoding="utf-8")
        api = HfApi()
        api.create_repo(args.repo, private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.repo, commit_message="Upload tokenforge-32k")
    print(f"https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
