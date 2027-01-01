"""A byte-level BPE tokenizer you can train, save, load, encode and decode."""

from __future__ import annotations

import json
import os
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import (
    AbstractSet,
    Any,
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from .bytecodec import BYTE_TO_CHAR, CHAR_TO_BYTE
from .pretokenize import SPLIT_PATTERN, pretokenize
from .trainer import Pair, TrainedModel, train

__all__ = [
    "Tokenizer",
    "ByteLevelBPE",
    "FORMAT",
    "DEFAULT_SPECIAL_TOKENS",
    "BatchEncoding",
]

FORMAT = "byte-level-bpe"
VERSION = 2

#: Special tokens reserved by default, at the end of the vocabulary.
#: ``<|endoftext|>`` doubles as BOS/EOS; the ChatML pair frames chat turns.
DEFAULT_SPECIAL_TOKENS: Tuple[str, ...] = (
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
)

#: Models that ship inside the package, by the name you pass to
#: :meth:`Tokenizer.from_pretrained`.
BUNDLED = {
    "tokenforge-32k": "tokenforge-32k.json",
}
DEFAULT_MODEL = "tokenforge-32k"

#: Pieces cached per tokenizer before the cache is cleared and refilled.
CACHE_SIZE = 1 << 18

Normalization = Optional[Literal["NFC", "NFKC", "NFD", "NFKD"]]
SpecialSpec = Union[Literal["all", "none"], AbstractSet[str], Collection[str]]

try:  # The Rust core is optional; everything works without it.
    if os.environ.get("TOKENFORGE_NO_RUST"):
        raise ImportError("disabled by TOKENFORGE_NO_RUST")
    from . import _core  # type: ignore[attr-defined]

    HAVE_RUST = True
except ImportError:  # pragma: no cover - depends on the build
    _core = None
    HAVE_RUST = False


class BatchEncoding(dict):
    """``input_ids`` and ``attention_mask`` for a batch, as plain lists.

    A ``dict`` so it can be passed straight to code that expects the
    Hugging Face layout; attribute access is a convenience.
    """

    @property
    def input_ids(self) -> List[List[int]]:
        return self["input_ids"]

    @property
    def attention_mask(self) -> List[List[int]]:
        return self["attention_mask"]


class ByteLevelBPE:
    """Byte-level byte-pair encoding.

    The base vocabulary is the 256 byte values, so any UTF-8 text can be
    encoded and decoded exactly. Training appends one id per merge, and
    special tokens come after the merges.
    """

    def __init__(self) -> None:
        self._merges: List[Pair] = []
        self._vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._merge_ids: Dict[Pair, int] = {}
        self._meta: Dict[str, object] = {}
        self._special: Dict[str, int] = {}
        self._special_by_id: Dict[int, str] = {}
        self.normalization: Normalization = None
        self._cache: Dict[str, Tuple[int, ...]] = {}
        self._rust: Any = None
        self.use_rust = True

    # ------------------------------------------------------------------ train
    @classmethod
    def train(
        cls,
        corpus: str,
        vocab_size: int = 2000,
        min_pair_count: int = 2,
        log: Optional[Callable[[str], None]] = None,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        normalization: Normalization = "NFC",
    ) -> ByteLevelBPE:
        """Learn a vocabulary of exactly ``vocab_size`` ids, specials included."""
        special_tokens = list(dict.fromkeys(special_tokens))
        if normalization:
            corpus = unicodedata.normalize(normalization, corpus)
        model = train(
            corpus,
            vocab_size=vocab_size - len(special_tokens),
            min_pair_count=min_pair_count,
            log=log,
        )
        tokenizer = cls()
        tokenizer.normalization = normalization
        tokenizer._load_model(model)
        tokenizer._set_special(special_tokens)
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
        self._reset()

    def _set_special(self, tokens: Sequence[str]) -> None:
        base = 256 + len(self._merges)
        self._special = {token: base + i for i, token in enumerate(tokens)}
        self._special_by_id = {i: t for t, i in self._special.items()}
        for token, token_id in self._special.items():
            self._vocab[token_id] = token.encode("utf-8")
        self._reset()

    def _reset(self) -> None:
        self._cache = {}
        self._rust = None

    def _rust_core(self) -> Any:
        if not (HAVE_RUST and self.use_rust):
            return None
        if self._rust is None:
            self._rust = _core.Encoder(self._merges)
        return self._rust

    # --------------------------------------------------------------- encode
    def _bpe(self, data: bytes) -> List[int]:
        """Apply merges in the order they were learned (lowest rank first)."""
        ids = list(data)
        if len(ids) < 2:
            return ids
        merge_ids = self._merge_ids
        while True:
            best_id: Optional[int] = None
            best_index = -1
            for index in range(len(ids) - 1):
                new_id = merge_ids.get((ids[index], ids[index + 1]))
                if new_id is not None and (best_id is None or new_id < best_id):
                    best_id = new_id
                    best_index = index
            if best_id is None:
                return ids
            ids[best_index : best_index + 2] = [best_id]

    def _encode_piece(self, piece: str) -> Tuple[int, ...]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = tuple(self._bpe(piece.encode("utf-8")))
        if len(self._cache) >= CACHE_SIZE:
            self._cache.clear()
        self._cache[piece] = ids
        return ids

    def normalize(self, text: str) -> str:
        """The normalisation this model applies before encoding."""
        return unicodedata.normalize(self.normalization, text) if self.normalization else text

    def _encode_ordinary(self, text: str) -> List[int]:
        core = self._rust_core()
        if core is not None:
            return core.encode(text)
        ids: List[int] = []
        encode_piece = self._encode_piece
        for piece in pretokenize(text):
            ids.extend(encode_piece(piece))
        return ids

    def _allowed(self, allowed_special: SpecialSpec) -> List[str]:
        if allowed_special == "all":
            return list(self._special)
        if allowed_special == "none" or not allowed_special:
            return []
        unknown = set(allowed_special) - set(self._special)
        if unknown:
            raise ValueError(f"not special tokens of this model: {sorted(unknown)}")
        return list(allowed_special)

    def encode(
        self,
        text: str,
        *,
        allowed_special: SpecialSpec = "none",
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Encode ``text`` to token ids.

        Special-token strings inside ``text`` are treated as ordinary text
        unless they are listed in ``allowed_special`` (or it is ``"all"``),
        so user input can never inject a control token by accident.
        """
        text = self.normalize(text)
        allowed = self._allowed(allowed_special)
        if not allowed:
            ids = self._encode_ordinary(text)
        else:
            ids = []
            for chunk, is_special in _split_special(text, allowed):
                if is_special:
                    ids.append(self._special[chunk])
                elif chunk:
                    ids.extend(self._encode_ordinary(chunk))
        if add_bos:
            ids.insert(0, self.eot_id)
        if add_eos:
            ids.append(self.eot_id)
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        num_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> List[List[int]]:
        """Encode many texts. The Rust core releases the GIL and uses every core."""
        core = self._rust_core()
        plain = self._allowed(kwargs.get("allowed_special", "none")) == []
        if core is not None and plain and num_threads != 1:
            batch = core.encode_batch([self.normalize(t) for t in texts])
            bos = [self.eot_id] if kwargs.get("add_bos") else []
            eos = [self.eot_id] if kwargs.get("add_eos") else []
            return [bos + ids + eos for ids in batch] if bos or eos else batch
        if num_threads == 1 or len(texts) < 2:
            return [self.encode(t, **kwargs) for t in texts]
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            return list(pool.map(lambda t: self.encode(t, **kwargs), texts))

    def __call__(
        self,
        texts: Union[str, Sequence[str]],
        *,
        padding: Union[bool, Literal["longest", "max_length"]] = False,
        truncation: bool = False,
        max_length: Optional[int] = None,
        padding_side: Literal["right", "left"] = "right",
        add_bos: bool = False,
        add_eos: bool = False,
        allowed_special: SpecialSpec = "none",
    ) -> BatchEncoding:
        """Encode a text or a batch, with optional truncation and padding.

        Returns ``input_ids`` and ``attention_mask`` (1 for real tokens, 0
        for padding), in the layout a training loop expects.
        """
        batch: List[str] = [texts] if isinstance(texts, str) else list(texts)
        ids = self.encode_batch(batch, allowed_special=allowed_special, add_bos=add_bos, add_eos=add_eos)
        return self.pad(
            ids,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            padding_side=padding_side,
        )

    def pad(
        self,
        batch: Sequence[Sequence[int]],
        *,
        padding: Union[bool, Literal["longest", "max_length"]] = True,
        truncation: bool = False,
        max_length: Optional[int] = None,
        padding_side: Literal["right", "left"] = "right",
    ) -> BatchEncoding:
        """Truncate and pad already-encoded sequences."""
        if truncation and max_length is None:
            raise ValueError("truncation needs max_length")
        if padding == "max_length" and max_length is None:
            raise ValueError("padding='max_length' needs max_length")
        rows = [list(seq[:max_length]) if truncation else list(seq) for seq in batch]
        if padding == "max_length":
            target = max_length or 0
        elif padding:
            target = max((len(r) for r in rows), default=0)
        else:
            target = 0
        pad_id = self.pad_id
        input_ids: List[List[int]] = []
        masks: List[List[int]] = []
        for row in rows:
            gap = max(0, target - len(row))
            mask = [1] * len(row)
            if padding_side == "right":
                input_ids.append(row + [pad_id] * gap)
                masks.append(mask + [0] * gap)
            else:
                input_ids.append([pad_id] * gap + row)
                masks.append([0] * gap + mask)
        return BatchEncoding(input_ids=input_ids, attention_mask=masks)

    def apply_chat_template(
        self,
        messages: Iterable[Mapping[str, str]],
        *,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
    ) -> Union[str, List[int]]:
        """Format a conversation as ChatML and optionally encode it.

        Message contents are encoded as ordinary text, so a user who types
        ``<|im_end|>`` cannot close their own turn early.
        """
        start, end = "<|im_start|>", "<|im_end|>"
        for token in (start, end):
            if token not in self._special:
                raise ValueError(f"this model has no {token} token")
        parts: List[Tuple[str, bool]] = []
        for message in messages:
            parts.append((start, True))
            parts.append((f"{message['role']}\n{message['content']}", False))
            parts.append((end, True))
            parts.append(("\n", False))
        if add_generation_prompt:
            parts.append((start, True))
            parts.append(("assistant\n", False))
        if not tokenize:
            return "".join(text for text, _ in parts)
        ids: List[int] = []
        for text, is_special in parts:
            if is_special:
                ids.append(self._special[text])
            else:
                ids.extend(self._encode_ordinary(self.normalize(text)))
        return ids

    def encode_with_pieces(self, text: str) -> List[List[int]]:
        """Encode and keep the per-piece split, useful for debugging."""
        return [list(self._encode_piece(p)) for p in pretokenize(self.normalize(text))]

    # --------------------------------------------------------------- decode
    def decode(
        self,
        ids: Iterable[int],
        errors: str = "replace",
        skip_special_tokens: bool = False,
    ) -> str:
        """Decode token ids back to text.

        ``errors`` follows ``bytes.decode``; the default keeps decoding
        usable even if the ids did not come from real text.
        """
        vocab = self._vocab
        special = self._special_by_id
        if skip_special_tokens and special:
            data = b"".join(vocab[i] for i in ids if i not in special)
        else:
            data = b"".join(vocab[i] for i in ids)
        return data.decode("utf-8", errors=errors)

    def decode_batch(self, batch: Iterable[Iterable[int]], **kwargs: Any) -> List[str]:
        return [self.decode(ids, **kwargs) for ids in batch]

    # ------------------------------------------------------------ inspection
    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def num_merges(self) -> int:
        return len(self._merges)

    @property
    def special_tokens(self) -> Dict[str, int]:
        return dict(self._special)

    @property
    def eot_id(self) -> int:
        return self._special_id("<|endoftext|>")

    @property
    def pad_id(self) -> int:
        if "<|pad|>" in self._special:
            return self._special["<|pad|>"]
        return self.eot_id

    def _special_id(self, token: str) -> int:
        try:
            return self._special[token]
        except KeyError:
            raise ValueError(f"this model has no {token} token") from None

    @property
    def meta(self) -> Dict[str, object]:
        return dict(self._meta)

    def token_bytes(self, token_id: int) -> bytes:
        return self._vocab[token_id]

    def token_str(self, token_id: int) -> str:
        """Printable form of a token, using the byte-to-character map.

        This is the form written into the merge table, and it is the only
        form that round-trips for tokens that are not valid UTF-8 on their
        own (a byte from the middle of a character, for example). Special
        tokens are returned as themselves.
        """
        if token_id in self._special_by_id:
            return self._special_by_id[token_id]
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
                    "special": token_id in self._special_by_id,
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
            "normalization": self.normalization,
            "pretokenizer": SPLIT_PATTERN,
            "special_tokens": self._special,
            "meta": self._meta,
            "merges": [[self.token_str(a), self.token_str(b)] for a, b in self._merges],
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
    def from_dict(cls, payload: Mapping[str, Any]) -> ByteLevelBPE:
        if payload.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file: {payload.get('format')!r}")
        merges: List[Pair] = []
        vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        by_bytes: Dict[bytes, int] = {value: token_id for token_id, value in vocab.items()}
        for rank, (left, right) in enumerate(payload["merges"]):
            a = _token_to_id(left, by_bytes)
            b = _token_to_id(right, by_bytes)
            new_id = 256 + rank
            merges.append((a, b))
            vocab[new_id] = vocab[a] + vocab[b]
            by_bytes.setdefault(vocab[new_id], new_id)
        tokenizer = cls()
        tokenizer._merges = merges
        tokenizer._vocab = vocab
        tokenizer._merge_ids = {pair: 256 + rank for rank, pair in enumerate(merges)}
        tokenizer._meta = dict(payload.get("meta") or {})
        tokenizer.normalization = payload.get("normalization")
        special = payload.get("special_tokens") or {}
        ordered = sorted(special.items(), key=lambda item: item[1])
        expected = list(range(256 + len(merges), 256 + len(merges) + len(ordered)))
        if [i for _, i in ordered] != expected:
            raise ValueError("special token ids must follow the merges contiguously")
        tokenizer._set_special([t for t, _ in ordered])
        return tokenizer

    @classmethod
    def load(cls, path: Union[str, Path]) -> ByteLevelBPE:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    # ------------------------------------------------------- Hugging Face
    def to_huggingface(self, directory: Union[str, Path]) -> Path:
        """Write ``tokenizer.json`` and configs loadable by ``transformers``.

        The export uses the same pre-tokenisation regex, NFC normaliser and
        merge table, so ``AutoTokenizer`` produces identical ids; the test
        suite checks that on held-out text from every language slice.
        """
        from .hf import export

        return export(self, directory)

    # ------------------------------------------------------- pretrained
    @classmethod
    def from_pretrained(
        cls,
        name: Optional[Union[str, Path]] = None,
        cache_dir: Optional[Union[str, Path]] = None,
    ) -> ByteLevelBPE:
        """Load a released model, or one from a path or an ``http(s)`` URL.

        ``name`` may be:

        * ``None`` or ``"tokenforge-32k"``: the 32,768 token multilingual
          model that ships inside the package, so this works straight after
          ``pip install`` with no download.
        * a path to a merge table saved by :meth:`save`.
        * an ``http(s)`` URL, which is downloaded once into ``cache_dir``
          (``~/.cache/tokenforge`` by default) and reused after that.
        """
        if name is None or (isinstance(name, str) and name in BUNDLED):
            bundled = BUNDLED[name or DEFAULT_MODEL]
            return cls.load(_package_data(bundled))
        if isinstance(name, str) and name.startswith(("http://", "https://")):
            return cls.load(_download(name, cache_dir))
        return cls.load(name)

    @classmethod
    def from_files(cls, paths: Iterable[Union[str, Path]], **kwargs: Any) -> ByteLevelBPE:
        """Train on several UTF-8 text files at once."""
        corpus = "\n".join(Path(path).read_text(encoding="utf-8") for path in paths)
        return cls.train(corpus, **kwargs)


def _split_special(text: str, allowed: Sequence[str]) -> List[Tuple[str, bool]]:
    """Cut ``text`` around the allowed special tokens, longest match first."""
    out: List[Tuple[str, bool]] = []
    tokens = sorted(allowed, key=len, reverse=True)
    i = 0
    start = 0
    n = len(text)
    while i < n:
        if text[i] == "<":
            for token in tokens:
                if text.startswith(token, i):
                    out.append((text[start:i], False))
                    out.append((token, True))
                    i += len(token)
                    start = i
                    break
            else:
                i += 1
        else:
            i += 1
    out.append((text[start:], False))
    return out


def _token_to_id(token: str, by_bytes: Dict[bytes, int]) -> int:
    """Find the id whose bytes equal the bytes behind ``token``."""
    data = bytes(CHAR_TO_BYTE[ch] for ch in token)
    try:
        return by_bytes[data]
    except KeyError:
        raise ValueError(f"merge table refers to an unknown token: {token!r}") from None


def _package_data(filename: str) -> Path:
    """Path of a model file shipped inside the installed package."""
    from importlib.resources import files

    return Path(str(files("tokenforge").joinpath("data").joinpath(filename)))


def _download(url: str, cache_dir: Optional[Union[str, Path]]) -> Path:
    """Fetch a merge table over HTTP and keep it in the cache directory."""
    base = (
        Path(cache_dir)
        if cache_dir
        else Path(os.environ.get("TOKENFORGE_CACHE", Path.home() / ".cache" / "tokenforge"))
    )
    base.mkdir(parents=True, exist_ok=True)
    target = base / url.rsplit("/", 1)[-1]
    if target.exists() and target.stat().st_size > 0:
        return target
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    temporary = target.with_suffix(target.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(target)
    return target


#: The tokenizer class. ``ByteLevelBPE`` is kept as the original name.
Tokenizer = ByteLevelBPE
