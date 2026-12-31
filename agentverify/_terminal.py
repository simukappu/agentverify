"""Text from cassettes, traces, and providers, made safe to print on a terminal."""

from __future__ import annotations

import unicodedata

# Bidirectional overrides and isolates can reorder what a reviewer sees, like escape sequences can hide it.
_BIDI = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")


def printable(text: str) -> str:
    """*text* with control characters (escape sequences included) and bidirectional controls written as ``\\x1b``-style escapes."""
    if text.isprintable():
        return text
    return "".join(
        c if c == " " or not (unicodedata.category(c) == "Cc" or c in _BIDI) else c.encode("unicode_escape").decode("ascii")
        for c in text
    )


def json_line(text: str) -> str:
    """A JSON line (``json.dumps(..., ensure_ascii=False)``) with DEL, C1, and bidirectional controls as ``\\uXXXX``
    escapes, which JSON reads back as the same characters (it escapes the C0 controls itself)."""
    return "".join(f"\\u{ord(c):04x}" if c in _BIDI or 0x7F <= ord(c) <= 0x9F else c for c in text)
