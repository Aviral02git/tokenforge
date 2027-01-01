"""Export a tokenforge model in the Hugging Face ``tokenizers`` format.

The files written here load with ``tokenizers.Tokenizer.from_file`` and
``transformers.AutoTokenizer.from_pretrained`` and need no tokenforge code at
load time. Nothing from either library is imported to write them.

The pipeline mirrors tokenforge exactly:

* normaliser: the model's Unicode normalisation (NFC for released models)
* pre-tokeniser: :data:`tokenforge.pretokenize.SPLIT_PATTERN` as an isolated
  ``Split``, then ``ByteLevel`` without its own regex, which maps bytes to the
  same printable characters tokenforge writes in its merge table
* model: ``BPE`` with the merges in learned order, so the lowest rank wins
  exactly as in :meth:`Tokenizer._bpe`
* decoder: ``ByteLevel``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Union

from .pretokenize import SPLIT_PATTERN

if TYPE_CHECKING:  # pragma: no cover
    from .tokenizer import ByteLevelBPE

__all__ = ["export", "tokenizer_json"]

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def tokenizer_json(tok: "ByteLevelBPE") -> Dict[str, Any]:
    """The ``tokenizer.json`` payload as a Python dict."""
    special = tok.special_tokens
    vocab: Dict[str, int] = {}
    for token_id in range(tok.vocab_size):
        if token_id in special.values():
            continue
        vocab[tok.token_str(token_id)] = token_id
    merges: List[str] = [
        f"{tok.token_str(a)} {tok.token_str(b)}" for a, b in tok._merges
    ]
    added = [
        {
            "id": token_id,
            "content": token,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for token, token_id in sorted(special.items(), key=lambda kv: kv[1])
    ]
    normalizer = {"type": tok.normalization} if tok.normalization else None
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": normalizer,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": SPLIT_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }


def export(tok: "ByteLevelBPE", directory: Union[str, Path]) -> Path:
    """Write ``tokenizer.json``, ``tokenizer_config.json`` and
    ``special_tokens_map.json`` into ``directory``."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(
        json.dumps(tokenizer_json(tok), ensure_ascii=False), encoding="utf-8"
    )
    special = tok.special_tokens
    eot = "<|endoftext|>" if "<|endoftext|>" in special else None
    pad = "<|pad|>" if "<|pad|>" in special else eot
    config: Dict[str, Any] = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 1_000_000_000,
        "clean_up_tokenization_spaces": False,
        "add_bos_token": False,
        "add_eos_token": False,
        "bos_token": eot,
        "eos_token": eot,
        "unk_token": None,
        "pad_token": pad,
        "additional_special_tokens": [
            t for t in special if t not in (eot, pad)
        ],
    }
    if "<|im_start|>" in special and "<|im_end|>" in special:
        config["chat_template"] = CHAT_TEMPLATE
    (out / "tokenizer_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    special_map = {
        "bos_token": eot,
        "eos_token": eot,
        "pad_token": pad,
        "additional_special_tokens": config["additional_special_tokens"],
    }
    (out / "special_tokens_map.json").write_text(
        json.dumps(special_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out
