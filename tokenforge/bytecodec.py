"""Reversible mapping between raw bytes and printable characters.

The tokenizer works on UTF-8 bytes, but a byte like 0x0A or 0x20 is
unreadable inside a merge table or a JSON file. GPT-2 solved this by
mapping the 256 byte values onto printable Unicode code points; this
module does the same thing from scratch so the saved merge table can be
opened in any editor and still round-trip exactly.
"""

from __future__ import annotations

__all__ = ["bytes_to_unicode", "unicode_to_bytes", "BYTE_TO_CHAR", "CHAR_TO_BYTE"]


def bytes_to_unicode() -> dict[int, str]:
    """Return a dict mapping every byte value 0..255 to one printable char."""
    # Bytes that are already printable in latin-1 keep their own character.
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    byte_values = list(printable)
    char_values = list(printable)
    next_free = 0
    for b in range(256):
        if b not in printable:
            byte_values.append(b)
            char_values.append(256 + next_free)
            next_free += 1
    return {b: chr(c) for b, c in zip(byte_values, char_values)}


BYTE_TO_CHAR: dict[int, str] = bytes_to_unicode()
CHAR_TO_BYTE: dict[str, int] = {ch: b for b, ch in BYTE_TO_CHAR.items()}


def unicode_to_bytes() -> dict[str, int]:
    """The inverse of :func:`bytes_to_unicode`."""
    return dict(CHAR_TO_BYTE)
