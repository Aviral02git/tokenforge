"""The training loop: count adjacent pairs, merge the best one, repeat.

The naive version of this algorithm re-counts every pair over the whole
corpus after each merge. That is O(merges x corpus) and gets slow fast.
This implementation keeps an incremental index instead:

* ``pair_counts`` is the weighted count of every adjacent pair, so the
  best pair is a max() away.
* ``pair_words`` maps a pair to the word indices that contain it, so a
  merge only touches the words it can actually change.

Everything is integer arithmetic on byte ids and ties are broken by the
pair itself, so the same corpus and vocab size always produce the same
merge table.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .pretokenize import pretokenize

__all__ = ["train", "TrainedModel", "merge_pair"]

Pair = Tuple[int, int]


@dataclass
class TrainedModel:
    """The result of a training run."""

    merges: List[Pair] = field(default_factory=list)
    vocab: Dict[int, bytes] = field(default_factory=dict)
    unique_pieces: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    seconds: float = 0.0

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)


def merge_pair(ids: List[int], a: int, b: int, new_id: int) -> List[int]:
    """Replace every non-overlapping (a, b) in ``ids`` with ``new_id``."""
    out: List[int] = []
    i = 0
    last = len(ids) - 1
    while i <= last:
        if i < last and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(
    corpus: str,
    vocab_size: int = 2000,
    min_pair_count: int = 2,
    log: Optional[Callable[[str], None]] = None,
) -> TrainedModel:
    """Learn a byte-level BPE merge table from ``corpus``.

    ``vocab_size`` counts the 256 byte tokens, so it asks for
    ``vocab_size - 256`` merges. Training stops early if the corpus runs
    out of pairs above ``min_pair_count``.
    """
    if vocab_size < 256:
        raise ValueError("vocab_size must be at least 256 (one id per byte)")
    if vocab_size > 1_000_000:
        raise ValueError("vocab_size is unreasonably large")

    started = time.perf_counter()
    piece_counts = Counter(pretokenize(corpus))
    words: List[List[int]] = [list(piece.encode("utf-8")) for piece in piece_counts]
    weights: List[int] = list(piece_counts.values())

    pair_counts: Counter = Counter()
    pair_words: Dict[Pair, set] = defaultdict(set)
    for index, ids in enumerate(words):
        weight = weights[index]
        for pair in zip(ids, ids[1:]):
            pair_counts[pair] += weight
            pair_words[pair].add(index)

    tokens_before = sum(len(ids) * w for ids, w in zip(words, weights))

    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    merges: List[Pair] = []
    target_merges = vocab_size - 256

    while len(merges) < target_merges and pair_counts:
        (a, b), count = max(
            pair_counts.items(), key=lambda item: (item[1], -item[0][0], -item[0][1])
        )
        if count < min_pair_count:
            break

        new_id = 256 + len(merges)
        merges.append((a, b))
        vocab[new_id] = vocab[a] + vocab[b]
        del pair_counts[(a, b)]

        for index in pair_words.pop((a, b), set()):
            old = words[index]
            new = merge_pair(old, a, b, new_id)
            if new == old:
                continue  # stale index: the word no longer holds this pair
            weight = weights[index]
            for pair in zip(old, old[1:]):
                pair_counts[pair] -= weight
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
            for pair in zip(new, new[1:]):
                pair_counts[pair] += weight
                pair_words[pair].add(index)
            words[index] = new

        if log and (len(merges) % 250 == 0 or len(merges) == target_merges):
            log(
                f"merge {len(merges):>5}/{target_merges}  "
                f"best pair {vocab[a]!r}+{vocab[b]!r} count={count}  "
                f"pairs left={len(pair_counts)}"
            )

    tokens_after = sum(len(ids) * w for ids, w in zip(words, weights))
    return TrainedModel(
        merges=merges,
        vocab=vocab,
        unique_pieces=len(words),
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        seconds=time.perf_counter() - started,
    )
