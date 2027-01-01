"""Gradio demo for Hugging Face Spaces: tokenforge against GPT-4 and GPT-4o.

Deploy: create a Gradio Space, copy this folder's app.py and requirements.txt
into it, and push. Run locally with ``python demo/app.py``.
"""

from __future__ import annotations

import html

import gradio as gr

from tokenforge import Tokenizer

TOK = Tokenizer.from_pretrained()
COLOURS = ["#f6d77a", "#a9cff2", "#f3a9bd", "#a9d8b8", "#d9c2f0"]
SAMPLES = [
    ["भारत की राजधानी नई दिल्ली है, और यहाँ की आबादी तीन करोड़ से ज़्यादा है।"],
    ["কলকাতা পশ্চিমবঙ্গের রাজধানী এবং ভারতের অন্যতম প্রাচীন শহর।"],
    ["சென்னை தமிழ்நாட்டின் தலைநகரம் மற்றும் ஒரு முக்கிய துறைமுக நகரம்."],
    ["హైదరాబాద్ తెలంగాణ రాష్ట్ర రాజధాని మరియు సాంకేతిక కేంద్రం."],
    ["yaar kal meeting 10 baje hai, tu time pe aa jana warna boss gussa ho jayega"],
]

try:
    import tiktoken

    OPENAI = {
        "GPT-4o (o200k_base)": tiktoken.get_encoding("o200k_base"),
        "GPT-4 (cl100k_base)": tiktoken.get_encoding("cl100k_base"),
    }
except Exception:  # pragma: no cover - the demo still works without them
    OPENAI = {}


def chips(pieces: list[bytes]) -> str:
    spans = []
    for i, raw in enumerate(pieces):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.hex(" ")
        spans.append(
            f'<span style="background:{COLOURS[i % 5]};padding:1px 3px;border-radius:3px;'
            f'white-space:pre;margin:1px;display:inline-block">{html.escape(text)}</span>'
        )
    return "".join(spans)


def compare(text: str) -> str:
    rows = []
    ids = TOK.encode(text)
    rows.append(("tokenforge 32k", len(ids), chips([TOK.token_bytes(i) for i in ids])))
    for name, enc in OPENAI.items():
        theirs = enc.encode_ordinary(text)
        rows.append((name, len(theirs), chips([enc.decode_single_token_bytes(i) for i in theirs])))
    out = []
    for name, count, body in rows:
        out.append(
            f"<div style='margin:14px 0'><b>{name}</b>: {count} tokens"
            f"<div style='margin-top:6px;font-size:18px;line-height:1.6'>{body}</div></div>"
        )
    return "".join(out)


demo = gr.Interface(
    fn=compare,
    inputs=gr.Textbox(lines=4, label="Text", value=SAMPLES[0][0]),
    outputs=gr.HTML(),
    examples=SAMPLES,
    title="tokenforge: a tokenizer for Indian languages",
    description="Each coloured block is one token. Fewer tokens means more text per context window.",
    live=True,
)

if __name__ == "__main__":
    demo.launch()
