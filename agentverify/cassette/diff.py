"""Compare two cassettes without running anything: ``cassette_diff`` and ``agentverify diff``.

By default the comparison covers what request matching compares (the model, the tool names and schemas, the system prompt, the user's text) and what drift compares (tool results, the number and roles of the messages, the provider's other parameters), and the number of interactions. ``full=True`` also compares the rest of each request (the model's earlier answers in the history) and each response (its text, tool calls, and model version). Only the places that differ are returned, never the values.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Union

from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
from agentverify.cassette.drift import compile_ignore, drift, ignored
from agentverify.cassette.texts import _NULLS, _leaves, iter_request_texts

Interactions = list[tuple[NormalizedRequest, NormalizedResponse]]


def _load(source: Union[str, Path]) -> Interactions:
    from agentverify.cassette.io import _parse_interactions, load_document

    return _parse_interactions(load_document(Path(source)))[1]


def _response_texts(response: NormalizedResponse, index: int) -> Iterator[tuple[str, str]]:
    where = f"response[{index}]"
    if response.content is not None:
        yield f"{where}.text", response.content
    for k, call in enumerate(response.tool_calls or []):
        name = call.get("name", "?") if isinstance(call, dict) else "?"
        yield f"{where}.tool_call[{k}]({name}).name", str(name)
        yield from _leaves(call.get("arguments") if isinstance(call, dict) else call, f"{where}.tool_call[{k}]({name}).arguments", payload=True)
    if response.raw_metadata.get("model"):
        yield f"{where}.model", str(response.raw_metadata["model"])


def _all_texts(request: NormalizedRequest, response: NormalizedResponse, index: int) -> dict[str, str]:
    texts: dict[str, str] = {}
    token = _NULLS.set(True)
    try:
        for where, text in iter_request_texts(request):
            texts[f"request[{index}]" + where[len("request[0]") :]] = text
        texts.update(_response_texts(response, index))
    finally:
        _NULLS.reset(token)
    return texts


_SYSTEM_MESSAGE = re.compile(r"\.message\[\d+\]\((system|developer)\)\.")
_USER_TEXT = re.compile(r"\.message\[\d+\]\(user\)\.(text|content\[\d+\]\.text)$")


def _matched(where: str) -> bool:
    """A place request matching compares: the system prompt (a parameter, or a system / developer message), a tool definition, or the user's text."""
    after = where.split("]", 1)[1]
    return after.startswith((".system", ".tool[")) or bool(_SYSTEM_MESSAGE.match(after)) or bool(_USER_TEXT.match(after))


def _default_texts(request: NormalizedRequest, index: int, normalize: Callable[[str], str]) -> dict[str, str]:
    texts = {where: normalize(text) for where, text in _all_texts(request, NormalizedResponse(), index).items() if where.startswith("request[") and _matched(where)}
    if request.model:
        texts[f"request[{index}].model"] = request.model
    return texts


def cassette_diff(a: Union[str, Path], b: Union[str, Path], ignore: Optional[Iterable[str]] = None, full: bool = False, *, everything: Optional[bool] = None) -> list[str]:
    """The places where cassette *b* differs from cassette *a*, as ``where`` strings (no values).

    Args:
        a: The first cassette (the recording, say).
        b: The second (a sample, or next week's recording).
        ignore: Globs over the places, as for ``drift_ignore`` (``request[*].message[*].tool_result[*].now``).
        full: Compare every request and response text too, not only what request matching and drift compare (the command's ``--all``). ``everything=`` is the old name, deprecated.
    """
    if everything is not None:
        from agentverify._deprecation import deprecated

        deprecated("cassette_diff(everything=...)", "full=")
        full = everything
    return _diff(a, b, compile_ignore(ignore), full)


def _diff(a: Union[str, Path], b: Union[str, Path], patterns: list[re.Pattern[str]], full: bool, normalize: Callable[[str], str] = lambda text: text) -> list[str]:
    """``cassette_diff``; *normalize* applies a recorder's ``match_ignore`` (the record-stale summary)."""
    first, second = _load(a), _load(b)
    places: list[str] = []
    if len(first) != len(second):
        places.append(f"interactions (count {len(first)} → {len(second)})")
    for index, ((request_a, response_a), (request_b, response_b)) in enumerate(zip(first, second)):
        found = drift(request_a, request_b, index, patterns, normalize)
        before, after = _default_texts(request_a, index, normalize), _default_texts(request_b, index, normalize)
        found += [where for where in set(before) | set(after) if before.get(where) != after.get(where) and not ignored(where, patterns)]
        if full:
            before, after = _all_texts(request_a, response_a, index), _all_texts(request_b, response_b, index)
            found += [where for where in sorted(set(before) | set(after)) if before.get(where) != after.get(where) and not ignored(where, patterns)]
        places.extend(sorted(set(found)))  # drift's places come again in the full comparison
    return places
