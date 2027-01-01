"""Does the tokenizer make a language model better? A controlled experiment.

Three tokenizers, all trained on the *same* 24.7 MB corpus at the *same*
32,768-token vocabulary, so the only thing that differs is the algorithm:

* ``tokenforge``  this repository: byte-level BPE, Indic-aware pre-tokeniser
* ``gpt2-bpe``    byte-level BPE with GPT-2's pre-tokeniser (Hugging Face
                  ``tokenizers``), the recipe behind GPT-2 / RoBERTa / Llama 3
* ``unigram``     SentencePiece unigram with byte fallback, the recipe behind
                  T5 / mT5 / Gemma

For each, the same small GPT is trained from scratch for the same number of
steps at the same tokens per step (equal compute), then scored on held-out
text per language in **bits per byte**, which is comparable across
tokenizers because it divides by bytes of text, not by tokens.

    python scripts/lm_experiment.py              # full run, writes results/lm_experiment.md
    python scripts/lm_experiment.py --steps 50   # smoke test

Needs ``torch``, ``tokenizers<1`` and ``sentencepiece``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tokenforge import Tokenizer  # noqa: E402

CORPUS = ROOT / "data" / "corpus"
EVAL = ROOT / "data" / "eval"
WORK = ROOT / "results" / "lm_work"
SLICES = ["en", "hi", "bn", "ta", "te", "mr", "hinglish"]
VOCAB = 32768


# --------------------------------------------------------------- tokenizers
def corpus_files() -> List[Path]:
    return sorted(p for p in CORPUS.glob("*.txt") if not p.name.endswith(".titles.txt"))


def build_tokenforge() -> Callable[[str], List[int]]:
    tok = Tokenizer.from_pretrained()
    return tok.encode


def build_gpt2_bpe() -> Callable[[str], List[int]]:
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers import decoders, models, pre_tokenizers, trainers

    path = WORK / "gpt2-bpe-32k.json"
    if not path.exists():
        hf = HFTokenizer(models.BPE())
        hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        hf.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB,
            special_tokens=["<|endoftext|>", "<|pad|>", "<|im_start|>", "<|im_end|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        hf.train([str(p) for p in corpus_files()], trainer)
        hf.save(str(path))
    hf = HFTokenizer.from_file(str(path))
    return lambda text: hf.encode(text, add_special_tokens=False).ids


def build_unigram() -> Callable[[str], List[int]]:
    import sentencepiece as spm

    prefix = WORK / "unigram-32k"
    if not prefix.with_suffix(".model").exists():
        spm.SentencePieceTrainer.train(
            input=",".join(str(p) for p in corpus_files()),
            model_prefix=str(prefix),
            vocab_size=VOCAB,
            model_type="unigram",
            byte_fallback=True,
            character_coverage=0.9995,
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            split_digits=True,
            input_sentence_size=2_000_000,
            shuffle_input_sentence=True,
            max_sentence_length=16384,
            num_threads=2,
            minloglevel=2,
        )
    sp = spm.SentencePieceProcessor(model_file=str(prefix.with_suffix(".model")))
    return lambda text: sp.encode(text, out_type=int)


BUILDERS: Dict[str, Callable[[], Callable[[str], List[int]]]] = {
    "tokenforge": build_tokenforge,
    "gpt2-bpe": build_gpt2_bpe,
    "unigram": build_unigram,
}


# -------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab: int, ctx: int, d: int, layers: int, heads: int) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        mask = torch.triu(torch.full((ctx, ctx), float("-inf")), diagonal=1)
        self.register_buffer("mask", mask)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t))
        mask = self.mask[:t, :t]
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln(x))


# -------------------------------------------------------------- experiment
def encode_corpus(name: str, encode: Callable[[str], List[int]]) -> np.ndarray:
    cache = WORK / f"{name}.train.npy"
    if cache.exists():
        return np.load(cache)
    ids: List[int] = []
    for path in corpus_files():
        for line in path.read_text(encoding="utf-8").split("\n\n"):
            if line.strip():
                ids.extend(encode(line + "\n\n"))
    arr = np.array(ids, dtype=np.int32)
    np.save(cache, arr)
    return arr


@torch.no_grad()
def bits_per_byte(model: GPT, encode: Callable[[str], List[int]], text: str, ctx: int) -> float:
    ids = encode(text)
    n_bytes = len(text.encode("utf-8"))
    total = 0.0
    model.eval()
    # Non-overlapping windows; the first token of each window is predicted
    # from nothing, which costs every tokenizer the same small amount.
    for start in range(0, len(ids) - 1, ctx):
        chunk = torch.tensor(ids[start : start + ctx + 1])[None]
        if chunk.shape[1] < 2:
            break
        logits = model(chunk[:, :-1])
        total += F.cross_entropy(logits[0], chunk[0, 1:], reduction="sum").item()
    model.train()
    return total / math.log(2) / n_bytes


def run(name: str, args: argparse.Namespace) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    encode = BUILDERS[name]()
    data = encode_corpus(name, encode)
    corpus_bytes = sum(p.stat().st_size for p in corpus_files())
    model = GPT(VOCAB, args.ctx, args.d, args.layers, args.heads)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = max(1, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))),
    )
    started = time.time()
    for step in range(args.steps):
        starts = rng.integers(0, len(data) - args.ctx - 1, size=args.batch)
        batch = torch.from_numpy(np.stack([data[s : s + args.ctx + 1] for s in starts]).astype(np.int64))
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(1, args.steps // 10) == 0 or step == args.steps - 1:
            print(f"[{name}] step {step:>5} loss {loss.item():.3f} {time.time() - started:.0f}s", flush=True)
    seconds = time.time() - started
    bpb = {}
    for code in SLICES:
        text = (EVAL / f"{code}.txt").read_text(encoding="utf-8")[: args.eval_chars]
        bpb[code] = bits_per_byte(model, encode, text, args.ctx)
        print(f"[{name}] {code:9} {bpb[code]:.4f} bits/byte", flush=True)
    bytes_per_token = corpus_bytes / len(data)
    return {
        "tokenizer": name,
        "params": params,
        "train_tokens": len(data),
        "corpus_bytes_per_token": bytes_per_token,
        "bytes_seen": args.steps * args.batch * args.ctx * bytes_per_token,
        "train_seconds": seconds,
        "bpb": bpb,
    }


def report(results: List[Dict[str, object]], args: argparse.Namespace) -> str:
    names = [r["tokenizer"] for r in results]
    lines = ["# Downstream language-model experiment", ""]
    lines.append(
        f"Same GPT ({results[0]['params'] / 1e6:.1f}M parameters, {args.layers} layers, d={args.d}, "
        f"context {args.ctx} tokens, tied embeddings) trained from scratch for {args.steps} steps of "
        f"{args.batch}x{args.ctx} tokens with each tokenizer. All three tokenizers were trained on the "
        f"same 24.7 MB corpus at the same {VOCAB:,}-token vocabulary. Scores are **bits per byte** on "
        f"the first {args.eval_chars:,} characters of each held-out slice: lower is better, and it is "
        "comparable across tokenizers because it is normalised by bytes of text, not by tokens. "
        f"Seed {args.seed}. Reproduce with `python scripts/lm_experiment.py`."
    )
    lines.append("")
    lines.append("| slice | " + " | ".join(names) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(names)) + " |")
    for code in SLICES:
        vals = [r["bpb"][code] for r in results]  # type: ignore[index]
        best = min(vals)
        cells = [f"**{v:.3f}**" if v == best else f"{v:.3f}" for v in vals]
        lines.append(f"| {code} | " + " | ".join(cells) + " |")
    means = [sum(r["bpb"].values()) / len(SLICES) for r in results]  # type: ignore[union-attr]
    lines.append("| **mean** | " + " | ".join(f"{m:.3f}" for m in means) + " |")
    lines.append("")
    lines.append("| | " + " | ".join(names) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(names)) + " |")
    lines.append(
        "| corpus bytes per token | "
        + " | ".join(f"{r['corpus_bytes_per_token']:.2f}" for r in results)
        + " |"
    )
    lines.append(
        "| text seen in training (MB) | " + " | ".join(f"{r['bytes_seen'] / 1e6:.1f}" for r in results) + " |"
    )
    lines.append("| train time (s) | " + " | ".join(f"{r['train_seconds']:.0f}" for r in results) + " |")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tokenizers", nargs="+", default=list(BUILDERS))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--ctx", type=int, default=128)
    parser.add_argument("--d", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-chars", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/lm_experiment.md")
    args = parser.parse_args()
    torch.set_num_threads(torch.get_num_threads())
    WORK.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    results = [run(name, args) for name in args.tokenizers]
    (WORK / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    text = report(results, args)
    (ROOT / args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
