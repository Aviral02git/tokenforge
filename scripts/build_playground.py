"""Build the browser playground: one self-contained HTML file.

Inlines ``playground/tokenforge.js`` and the released model (merges as id
pairs, about 360 KB) into ``playground/template.html`` and writes
``docs/index.html``, ready for GitHub Pages (Settings > Pages > ``docs/``).

If Node.js is installed, the JavaScript encoder is first checked against the
Python package on every held-out slice, every FLORES file and 2,000 random
strings, and the build fails on any difference.

    python scripts/build_playground.py
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenforge import Tokenizer  # noqa: E402

CHECK_JS = r"""
const { Tokenizer } = require(process.argv[2]);
const fs = require("fs");
const t = new Tokenizer(JSON.parse(fs.readFileSync(process.argv[3], "utf8")));
const cases = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));
let bad = 0;
cases.texts.forEach((x, i) => {
  const a = t.encode(x), b = cases.ids[i];
  if (a.length !== b.length || a.some((v, k) => v !== b[k])) bad++;
});
console.log(JSON.stringify({ cases: cases.texts.length, diffs: bad }));
process.exit(bad ? 1 : 0);
"""


def model_payload(tok: Tokenizer) -> dict:
    return {
        "merges": [list(pair) for pair in tok._merges],
        "special_tokens": tok.special_tokens,
        "normalization": tok.normalization,
    }


def check_with_node(tok: Tokenizer, model: dict) -> None:
    node = shutil.which("node")
    if not node:
        print("node not found: skipping the JavaScript parity check", file=sys.stderr)
        return
    texts = [p.read_text(encoding="utf-8") for p in sorted((ROOT / "data" / "eval").glob("*.txt"))]
    texts += [p.read_text(encoding="utf-8") for p in sorted((ROOT / "data" / "flores200").glob("*"))]
    rng = random.Random(0)
    pool = [
        chr(c)
        for c in list(range(0x20, 0x3000)) + list(range(0x1F300, 0x1F700))
        if unicodedata.category(chr(c)) not in ("Cs", "Cn")
    ] + list("\u200c\u200d\x1c\x85\ufeff \n\t'sSlLdD0123")
    texts += ["".join(rng.choice(pool) for _ in range(rng.randint(0, 20))) for _ in range(2000)]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "model.json").write_text(json.dumps(model), encoding="utf-8")
        (d / "cases.json").write_text(
            json.dumps({"texts": texts, "ids": [tok.encode(t) for t in texts]}), encoding="utf-8"
        )
        (d / "check.js").write_text(CHECK_JS, encoding="utf-8")
        result = subprocess.run(
            [
                node,
                str(d / "check.js"),
                str(ROOT / "playground" / "tokenforge.js"),
                str(d / "model.json"),
                str(d / "cases.json"),
            ],
            capture_output=True,
            text=True,
        )
    print(f"JavaScript parity: {result.stdout.strip()}", file=sys.stderr)
    if result.returncode != 0:
        raise SystemExit("the JavaScript encoder disagrees with Python; not building")


def main() -> int:
    tok = Tokenizer.from_pretrained()
    model = model_payload(tok)
    check_with_node(tok, model)
    template = (ROOT / "playground" / "template.html").read_text(encoding="utf-8")
    js = (ROOT / "playground" / "tokenforge.js").read_text(encoding="utf-8")
    html = template.replace("__TOKENFORGE_JS__", js).replace(
        "__MODEL__", json.dumps(model, separators=(",", ":"))
    )
    out = ROOT / "docs" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
