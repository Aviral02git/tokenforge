"""Split text into the units BPE is allowed to merge inside.

Merges never cross a piece boundary, so this step decides what the
learned vocabulary can and cannot represent. It follows the GPT-2 rule
(contractions, optional single leading space, letter runs, digit runs,
symbol runs, whitespace runs) with one deliberate change for Indic
scripts: combining marks stay attached to the letter they belong to.

Without that change a Devanagari syllable like "कि" is two separate
pieces (क + ि) and no merge can ever join them, which wastes vocabulary
on every Hindi word. Keeping the cluster together lets BPE learn whole
syllables instead.
"""

from __future__ import annotations

import unicodedata
from typing import List

__all__ = ["pretokenize", "is_letter", "is_mark"]

CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def is_mark(ch: str) -> bool:
    """Combining marks: vowel signs, viramas, nasal marks, tone marks."""
    return unicodedata.category(ch) in ("Mn", "Mc", "Me")


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


def _is_space(ch: str) -> bool:
    return ch.isspace()


def _word_run(text: str, i: int) -> int:
    """End index of a run of letters, each followed by its combining marks."""
    n = len(text)
    while i < n and is_letter(text[i]):
        i += 1
        while i < n and is_mark(text[i]):
            i += 1
    return i


def _number_run(text: str, i: int) -> int:
    n = len(text)
    while i < n and _is_number(text[i]):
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
    before the byte step.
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
        head = text[i : i + 3].lower()
        matched = ""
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
