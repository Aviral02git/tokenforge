"""Split text into the units BPE is allowed to merge inside.

Merges never cross a piece boundary, so this step decides what the
learned vocabulary can and cannot represent. It follows the GPT-2 rule
(contractions, optional single leading space, letter runs, digit runs,
symbol runs, whitespace runs) with three deliberate changes:

1. **Indic clusters stay whole.** A combining mark (vowel sign, virama,
   nukta, anusvara) stays attached to the letter it belongs to. Without
   this, "कि" is two pieces (क + ि) and no merge can ever join them.
2. **Zero-width joiners are part of the word.** U+200C (ZWNJ) and U+200D
   (ZWJ) are format characters, not punctuation. They select conjunct
   shapes in Marathi, Bengali, Telugu and Malayalam ("क्‍ष", eyelash ra), so
   they stay inside the word rather than cutting it in three.
3. **Digits come in groups of at most three**, as in GPT-4's cl100k. A
   long number no longer becomes one piece that the vocabulary can only
   memorise, and "2026" and "20260101" share the same digit tokens.

The same rule is written as a single regular expression in
:data:`SPLIT_PATTERN`, which is what the Hugging Face export uses. The test
suite checks that both give identical pieces.
"""

from __future__ import annotations

import unicodedata
from typing import List

__all__ = [
    "pretokenize",
    "is_letter",
    "is_mark",
    "is_joiner",
    "MAX_DIGITS",
    "SPLIT_PATTERN",
]

CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
JOINERS = frozenset("\u200c\u200d")
MAX_DIGITS = 3

#: The pre-tokenisation rule as one regex (Oniguruma / ``regex`` syntax).
#: Alternatives are tried in order at every position, like the loop below.
SPLIT_PATTERN = (
    r" ?'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])"
    "| ?(?:\\p{L}[\\p{M}\u200c\u200d]*)+"
    r"| ?\p{N}{1,3}\p{M}*"
    r"| ?[^\s\p{L}\p{N}]+"
    r"|\s+(?= \S)"
    r"|\s*[^\S ](?!\s)"
    r"|\s+"
)


def is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def is_mark(ch: str) -> bool:
    """Combining marks: vowel signs, viramas, nasal marks, tone marks."""
    return unicodedata.category(ch) in ("Mn", "Mc", "Me")


def is_joiner(ch: str) -> bool:
    """Zero-width non-joiner and joiner, which shape Indic conjuncts."""
    return ch in JOINERS


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


#: ``str.isspace`` also accepts the four ASCII information separators, which
#: are not Unicode White_Space and which ``\s`` in a regex does not match.
_NOT_SPACE = frozenset("\x1c\x1d\x1e\x1f")


def _is_space(ch: str) -> bool:
    return ch.isspace() and ch not in _NOT_SPACE


def _word_run(text: str, i: int) -> int:
    """End of a run of letters, each followed by its marks and joiners."""
    n = len(text)
    while i < n and is_letter(text[i]):
        i += 1
        while i < n and (is_mark(text[i]) or text[i] in JOINERS):
            i += 1
    return i


def _number_run(text: str, i: int) -> int:
    """At most :data:`MAX_DIGITS` digits, then any marks attached to them."""
    n = len(text)
    stop = i + MAX_DIGITS
    while i < n and i < stop and _is_number(text[i]):
        i += 1
    while i < n and is_mark(text[i]):
        i += 1
    return i


def _symbol_run(text: str, i: int) -> int:
    n = len(text)
    while i < n:
        ch = text[i]
        if _is_space(ch) or is_letter(ch) or _is_number(ch):
            break
        i += 1
    return i


def pretokenize(text: str) -> List[str]:
    """Return the pre-tokenisation of ``text``.

    The pieces concatenate back to ``text`` exactly, so nothing is lost
    before the byte step. Normalisation, if any, happens before this.
    """
    pieces: List[str] = []
    n = len(text)
    i = 0
    pending_space = False

    while i < n:
        ch = text[i]

        if _is_space(ch):
            j = i
            while j < n and _is_space(text[j]):
                j += 1
            if j >= n:
                # Trailing whitespace stands on its own.
                pieces.append(text[i:j])
                i = j
                continue
            if text[j - 1] == " ":
                # Every space but the last stands alone; the last one is
                # glued to the piece that follows, the way GPT-2 does it.
                if j - i > 1:
                    pieces.append(text[i : j - 1])
                pending_space = True
            else:
                # Tabs and newlines are not the optional leading space.
                pieces.append(text[i:j])
            i = j
            continue

        start = i
        matched = ""
        if ch == "'":
            # ASCII-only case folding, so "'ſ" (long s) is not a contraction;
            # str.lower() and regex (?i) disagree on such letters.
            head = "".join(c.lower() if c.isascii() else "\0" for c in text[i : i + 3])
            for contraction in CONTRACTIONS:
                if head.startswith(contraction):
                    matched = contraction
                    break

        if matched:
            i += len(matched)
        elif is_letter(ch):
            i = _word_run(text, i)
        elif _is_number(ch):
            i = _number_run(text, i)
        else:
            i = _symbol_run(text, i)

        if i == start:  # defensive: never emit an empty piece
            i += 1

        piece = text[start:i]
        if pending_space:
            piece = " " + piece
            pending_space = False
        pieces.append(piece)

    return pieces
