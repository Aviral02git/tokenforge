"""A byte-level BPE tokenizer you can train, save, load, encode and decode."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

from .bytecodec import BYTE_TO_CHAR, CHAR_TO_BYTE
from .pretokenize import pretokenize
from .trainer import Pair, TrainedModel, train

__all__ = ["ByteLevelBPE", "FORMAT"]

FORMAT = "byte-level-bpe"
VERSION = 1


class ByteLevelBPE:
    """Byte-level byte-pair encoding.

    The base vocabulary is the 256 byte values, so any UTF-8 text can be
    encoded and decoded exactly. Training appends one id per merge.
    """

    def __init__(self) -> None:
        self._merges: List[Pair] = []
        self._vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._merge_ids: Dict[Pair, int] = {}
        self._meta: Dict[str, object] = {}

    # ------------------------------------------------------------------ train
    @classmethod
    def train(
        cls,
        corpus: str,
        vocab_size: int = 2000,
        min_pair_count: int = 2,
        log=None,
    ) -> "ByteLevelBPE":
        model = train(corpus, vocab_size=vocab_size, min_pair_count=min_pair_count, log=log)
        tokenizer = cls()
        tokenizer._load_model(model)
        tokenizer._meta = {
            "corpus_bytes": len(corpus.encode("utf-8")),
            "unique_pieces": model.unique_pieces,
            "tokens_before_merges": model.tokens_before,
            "tokens_after_merges": model.tokens_after,
            "train_seconds": round(model.seconds, 2),
        }
        return tokenizer

    def _load_model(self, model: TrainedModel) -> None:
        self._merges = list(model.merges)
        self._vocab = dict(model.vocab)
        self._merge_ids = {pair: 256 + rank for rank, pair in enumerate(self._merges)}

    # --------------------------------------------------------------- encode
    def _encode_piece(self, data: bytes) -> List[int]:
        ids = list(data)
        if len(ids) < 2:
            return ids
        merge_ids = self._merge_ids
        while True:
            best_rank: Optional[int] = None
            best_index = -1
            for index in range(len(ids) - 1):
                new_id = merge_ids.get((ids[index], ids[index + 1]))
                if new_id is not None:
                    rank = new_id - 256
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_index = index
            if best_rank is None:
                return ids
            pair = (ids[best_index], ids[best_index + 1])
            ids[best_index : best_index + 2] = [merge_ids[pair]]

    def encode(self, text: str) -> List[int]:
        """Encode ``text`` to token ids."""
        ids: List[int] = []
        for piece in pretokenize(text):
            ids.extend(self._encode_piece(piece.encode("utf-8")))
        return ids

    def encode_with_pieces(self, text: str) -> List[List[int]]:
        """Encode and keep the per-piece split, useful for debugging."""
        return [self._encode_piece(piece.encode("utf-8")) for piece in pretokenize(text)]

    # --------------------------------------------------------------- decode
    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        """Decode token ids back to text.

        ``errors`` follows ``bytes.decode``; the default keeps decoding
        usable even if the ids did not come from real text.
        """
        data = b"".join(self._vocab[i] for i in ids)
        return data.decode("utf-8", errors=errors)

    # ------------------------------------------------------------ inspection
    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def num_merges(self) -> int:
        return len(self._merges)

    @property
    def meta(self) -> Dict[str, object]:
        return dict(self._meta)

    def token_bytes(self, token_id: int) -> bytes:
        return self._vocab[token_id]

    def token_str(self, token_id: int) -> str:
        """Printable form of a token, using the byte-to-character map.

        This is the form written into the merge table, and it is the only
        form that round-trips for tokens that are not valid UTF-8 on their
        own (a byte from the middle of a character, for example).
        """
        return "".join(BYTE_TO_CHAR[b] for b in self._vocab[token_id])

    def token_display(self, token_id: int) -> str:
        """Readable form of a token: real text when the bytes are UTF-8."""
        raw = self._vocab[token_id]
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return self.token_str(token_id)

    def token_table(self) -> List[Dict[str, object]]:
        rows = []
        for token_id in range(len(self._vocab)):
            raw = self._vocab[token_id]
            rows.append(
                {
                    "id": token_id,
                    "token": self.token_str(token_id),
                    "bytes": len(raw),
                    "utf8": raw.decode("utf-8", errors="replace"),
                }
            )
        return rows

    # ---------------------------------------------------------- save / load
    def to_dict(self) -> Dict[str, object]:
        return {
            "format": FORMAT,
            "version": VERSION,
            "vocab_size": len(self._vocab),
            "num_merges": len(self._merges),
            "meta": self._meta,
            "merges": [
                [self.token_str(a), self.token_str(b)] for a, b in self._merges
            ],
        }

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "ByteLevelBPE":
        if payload.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file: {payload.get('format')!r}")
        merges: List[Pair] = []
        vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        by_bytes: Dict[bytes, int] = {value: token_id for token_id, value in vocab.items()}
        for rank, (left, right) in enumerate(payload["merges"]):  # type: ignore[index]
            a = _token_to_id(left, by_bytes)
            b = _token_to_id(right, by_bytes)
            new_id = 256 + rank
            merges.append((a, b))
            vocab[new_id] = vocab[a] + vocab[b]
            by_bytes[vocab[new_id]] = new_id
        tokenizer = cls()
        tokenizer._merges = merges
        tokenizer._vocab = vocab
        tokenizer._merge_ids = {pair: 256 + rank for rank, pair in enumerate(merges)}
        tokenizer._meta = dict(payload.get("meta") or {})  # type: ignore[arg-type]
        return tokenizer

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ByteLevelBPE":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def _token_to_id(token: str, by_bytes: Dict[bytes, int]) -> int:
    """Find the id whose bytes equal the bytes behind ``token``."""
    data = bytes(CHAR_TO_BYTE[ch] for ch in token)
    try:
        return by_bytes[data]
    except KeyError:
        raise ValueError(f"merge table refers to an unknown token: {token!r}") from None
