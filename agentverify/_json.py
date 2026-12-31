"""JSON from tool results, arguments, traces, and files: parsed only when it is safe to walk."""

from __future__ import annotations

import json
from typing import Any

#: How deeply parsed JSON (and a cassette document) may nest. agentverify walks values recursively, so deeper
#: nesting would overflow the stack; no tool result or recording nests anywhere near this.
MAX_DEPTH = 256


def depth_exceeds(value: Any, limit: int = MAX_DEPTH) -> bool:
    """Whether *value*'s lists and dicts nest more than *limit* deep, checked without recursion."""
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (dict, list)):
            if depth > limit:
                return True
            stack.extend((child, depth + 1) for child in (item.values() if isinstance(item, dict) else item))
    return False


def loads(text: str | bytes) -> Any:
    """``json.loads``, raising ``ValueError`` (as for text that is not JSON) when the value nests deeper than
    :data:`MAX_DEPTH`, instead of a value that overflows the stack later or ``RecursionError``."""
    try:
        value = json.loads(text)
    except RecursionError:
        raise ValueError("JSON nested too deep to parse") from None
    if depth_exceeds(value):
        raise ValueError(f"JSON nested more than {MAX_DEPTH} deep")
    return value
