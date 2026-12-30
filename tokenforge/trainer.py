"""The training loop: count adjacent pairs, merge the best one, repeat.

Two things make this fast enough for a corpus of tens of megabytes in pure
Python:

* **Incremental counts.** ``pair_counts`` holds the weighted count of every
  adjacent pair, and ``pair_words`` maps a pair to the words that contain it,
  so a merge only touches the words it can actually change. Re-counting the
  whole corpus after every merge is O(merges x corpus) and is what makes the
  naive version stall.
* **A bucket queue instead of a linear scan.** Pairs are grouped into buckets
  keyed by their count, and a heap of the distinct counts says which bucket is
  the fullest. Finding the best pair is then a heap peek, not a scan over
  every pair in the vocabulary. A pair moves between buckets when its count
  changes, which is O(1).

Everything is integer arithmetic on byte ids. Ties inside a bucket break on
insertion order, and the insertion order is a deterministic function of the
corpus, so the same corpus and vocabulary size always produce the same merge
table.
"""

from __future__ import annotations

import heapq
import time
from array import array
from collections import Counter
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
    merge_seconds: float = 0.0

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


class _Buckets:
    """Pairs grouped by count, with a heap over the distinct counts."""

    __slots__ = ("counts", "buckets", "heap")

    def __init__(self, counts: Dict[Pair, int]) -> None:
        self.counts = counts
        buckets: Dict[int, Dict[Pair, None]] = {}
        for pair, count in counts.items():
            bucket = buckets.get(count)
            if bucket is None:
                buckets[count] = {pair: None}
            else:
                bucket[pair] = None
        self.buckets = buckets
        self.heap = [-count for count in buckets]
        heapq.heapify(self.heap)

    def set(self, pair: Pair, value: int) -> None:
        """Move ``pair`` to ``value``, keeping counts and buckets in step."""
        counts = self.counts
        old = counts.get(pair, 0)
        if old == value:
            return
        if old:
            bucket = self.buckets.get(old)
            if bucket is not None:
                bucket.pop(pair, None)
                if not bucket:
                    del self.buckets[old]
        if value <= 0:
            counts.pop(pair, None)
            return
        counts[pair] = value
        bucket = self.buckets.get(value)
        if bucket is None:
            self.buckets[value] = {pair: None}
            heapq.heappush(self.heap, -value)
        else:
            bucket[pair] = None

    def drop(self, pair: Pair) -> None:
        self.set(pair, 0)

    def best(self) -> Optional[Tuple[Pair, int]]:
        """The most frequent pair, or ``None`` when the queue is empty."""
        buckets = self.buckets
        heap = self.heap
        counts = self.counts
        while heap:
            count = -heap[0]
            bucket = buckets.get(count)
            if not bucket:
                heapq.heappop(heap)
                continue
            for pair in bucket:
                if counts.get(pair) == count:
                    return pair, count
                bucket.pop(pair, None)  # stale entry, drop it and look again
            heapq.heappop(heap)
        return None


CHUNK_CHARS = 1 << 20


def _count_pieces(corpus: str) -> Counter:
    """Count pre-tokenised pieces without holding the whole list in memory.

    Chunks are cut at whitespace, so no piece is ever split across two of
    them and the counts are identical to a single ``pretokenize`` pass.
    """
    counts: Counter = Counter()
    if len(corpus) <= CHUNK_CHARS:
        counts.update(pretokenize(corpus))
        return counts
    start = 0
    end = 0
    while end < len(corpus):
        end = min(start + CHUNK_CHARS, len(corpus))
        if end < len(corpus):
            cut = corpus.find(" ", end)
            cut = len(corpus) if cut == -1 else cut + 1
            end = cut
        counts.update(pretokenize(corpus[start:end]))
        start = end
    return counts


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
    piece_counts = _count_pieces(corpus)
    words: List[List[int]] = [list(piece.encode("utf-8")) for piece in piece_counts]
    weights: List[int] = list(piece_counts.values())
    del piece_counts

    counts: Dict[Pair, int] = {}
    pair_words: Dict[Pair, array] = {}
    for index, ids in enumerate(words):
        weight = weights[index]
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + weight
            held = pair_words.get(pair)
            if held is None:
                pair_words[pair] = array("i", (index,))
            else:
                held.append(index)

    tokens_before = sum(len(ids) * w for ids, w in zip(words, weights))
    counted = time.perf_counter()

    queue = _Buckets(counts)
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    merges: List[Pair] = []
    target_merges = vocab_size - 256
    seen = bytearray(len(words))
    log_every = max(1, target_merges // 20)

    while len(merges) < target_merges:
        found = queue.best()
        if found is None:
            break
        (a, b), count = found
        if count < min_pair_count:
            break

        new_id = 256 + len(merges)
        merges.append((a, b))
        vocab[new_id] = vocab[a] + vocab[b]

        touched = pair_words.pop((a, b), None)
        queue.drop((a, b))
        if touched:
            for index in touched:
                if seen[index]:
                    continue
                seen[index] = 1
                old = words[index]
                new = merge_pair(old, a, b, new_id)
                if new == old:
                    continue  # stale index entry: this word lost the pair earlier
                weight = weights[index]
                for pair in zip(old, old[1:]):
                    if pair != (a, b):
                        queue.set(pair, counts.get(pair, 0) - weight)
                for pair in zip(new, new[1:]):
                    queue.set(pair, counts.get(pair, 0) + weight)
                    held = pair_words.get(pair)
                    if held is None:
                        pair_words[pair] = array("i", (index,))
                    else:
                        held.append(index)
                words[index] = new
            for index in touched:
                seen[index] = 0

        if log and (len(merges) % log_every == 0 or len(merges) == target_merges):
            log(
                f"merge {len(merges):>6}/{target_merges}  "
                f"{vocab[a]!r}+{vocab[b]!r} count={count}  "
                f"pairs={len(counts):,}  {time.perf_counter() - started:.0f}s"
            )

    merge_seconds = time.perf_counter() - counted
    tokens_after = sum(len(ids) * w for ids, w in zip(words, weights))
    return TrainedModel(
        merges=merges,
        vocab=vocab,
        unique_pieces=len(words),
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        seconds=time.perf_counter() - started,
        merge_seconds=merge_seconds,
    )
