"""Faults with a known answer: tool results changed by fixed rules.

``mutate_cassette(src, dst, rules)`` writes a copy of a cassette whose tool results are changed: in the recorded tool calls, and in every recorded request that carries them, so a replay sees the changed result, ``to_execution_result()`` shows it, and drift stays quiet. The LLM responses are the recorded ones, so on replay the final answer stays the same while the path is broken. ``cassette(tool_mutations=rules)`` applies the same rules to a live or recording run, where the model sees the changed result and the answer can change too.

A change names the place it changes by the end of its path, as ``iter_request_texts`` prints it (``temp``, ``properties.city``, ``devices[*].owner``), so the same rule finds the place in the tool's own result and in the provider's copy of it (a Bedrock ``toolResult``, an OpenAI tool message), whatever wrapping each adds. JSON text inside a result is read as the value it holds and written back as JSON. The same cassette and rules always give the same output.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence, Union
from agentverify import _json as safe_json

Token = Union[str, int]
_TOKEN = re.compile(r"\[(\d+|\*)\]|\.?([^.\[\]]+)")


def _pattern(path: str) -> list[Token]:
    tokens: list[Token] = []
    for index, key in _TOKEN.findall(path):
        tokens.append(key if key else ("*" if index == "*" else int(index)))
    if not tokens:
        raise ValueError(f"empty path: {path!r}")
    return tokens


def _show(tokens: Sequence[Token]) -> str:
    return "".join(f"[{t}]" if isinstance(t, int) else f".{t}" for t in tokens).lstrip(".")


class _Json:
    """A JSON text inside a result, held as the value it encodes until written back."""

    def __init__(self, value: Any, indent: Optional[int]) -> None:
        self.value, self.indent = value, indent


def _decode(value: Any) -> Any:
    if isinstance(value, str) and value[:1] in ("{", "["):
        try:
            return _Json(_decode(safe_json.loads(value)), 2 if "\n" in value else None)
        except (ValueError, RecursionError):
            return value
    if isinstance(value, dict):
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def _encode(value: Any) -> Any:
    if isinstance(value, _Json):
        return json.dumps(_encode(value.value), ensure_ascii=False, indent=value.indent)
    if isinstance(value, dict):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    return value


def _slots(node: Any, path: tuple[Token, ...] = ()) -> Iterator[tuple[tuple[Token, ...], Any, Token]]:
    """Every (path, container, key) inside *node*, outermost first; JSON texts are looked through."""
    if isinstance(node, _Json):
        yield from _slots(node.value, path)
    elif isinstance(node, dict):
        for key in list(node):
            yield path + (key,), node, key
            yield from _slots(node[key], path + (key,))
    elif isinstance(node, list):
        for index in range(len(node)):
            yield path + (index,), node, index
            yield from _slots(node[index], path + (index,))


def _ends_with(path: tuple[Token, ...], pattern: list[Token]) -> bool:
    if len(path) < len(pattern):
        return False
    return all(p == t or (p == "*" and isinstance(t, int)) for p, t in zip(pattern, path[len(path) - len(pattern) :]))


def _find(tree: Any, path: str) -> list[tuple[tuple[Token, ...], Any, Token]]:
    pattern = _pattern(path)
    return [slot for slot in _slots(tree) if _ends_with(slot[0], pattern)]


def _value(container: Any, key: Token) -> Any:
    value = container[key]
    return value.value if isinstance(value, _Json) else value


# -- Changes -------------------------------------------------------------------


class Change:
    """One change to a tool result. ``apply`` changes the decoded *tree* in place and returns the places it changed."""

    def __post_init__(self) -> None:
        for name in ("path", "a", "b"):  # a path that cannot match is an error now, not a silent no-op later
            if isinstance(getattr(self, name, None), str):
                _pattern(getattr(self, name))

    def apply(self, tree: Any) -> list[str]:  # pragma: no cover — abstract
        raise NotImplementedError


@dataclass
class _Replace(Change):
    path: str
    fn: Callable[[Any], Any]

    def apply(self, tree: Any) -> list[str]:
        places = []
        for where, container, key in _find(tree, self.path):
            new = _decode(self.fn(copy.deepcopy(_encode(_value(container, key)))))
            if isinstance(container[key], _Json) and not isinstance(new, _Json):
                new = _Json(new, container[key].indent) if isinstance(new, (dict, list)) else new
            container[key] = new
            places.append(_show(where))
        return places


@dataclass
class _Text(Change):
    old: str
    new: str

    def apply(self, tree: Any) -> list[str]:
        places = []
        for where, container, key in _find_all(tree):
            value = container[key]
            if isinstance(value, str) and self.old in value:
                container[key] = value.replace(self.old, self.new)
                places.append(_show(where) or "(result)")
        return places


def _find_all(tree: Any) -> list[tuple[tuple[Token, ...], Any, Token]]:
    return list(_slots(tree))


@dataclass
class _Drop(Change):
    path: str

    def apply(self, tree: Any) -> list[str]:
        found = _find(tree, self.path)
        for where, container, key in reversed(found):  # inner and later places first, so a removal moves no other
            del container[key]
        return [_show(where) for where, _, _ in found]


@dataclass
class _Swap(Change):
    a: str
    b: str

    def apply(self, tree: Any) -> list[str]:
        first, second = _find(tree, self.a), _find(tree, self.b)
        if not first or not second:
            return []
        (where_a, container_a, key_a), (where_b, container_b, key_b) = first[0], second[0]
        container_a[key_a], container_b[key_b] = container_b[key_b], container_a[key_a]
        return [_show(where_a), _show(where_b)]


@dataclass
class _Duplicate(Change):
    path: str
    index: int = -1

    def apply(self, tree: Any) -> list[str]:
        places = []
        for where, container, key in _find(tree, self.path):
            items = _value(container, key)
            if isinstance(items, list) and items:
                position = self.index if self.index >= 0 else len(items) + self.index
                if 0 <= position < len(items):
                    items.insert(position + 1, copy.deepcopy(items[position]))
                    places.append(_show(where + (position + 1,)))
        return places


@dataclass
class _ErrorAsSuccess(Change):
    """A tool error shown as a success with *result*; not a change to a result's content."""

    result: Any = "ok"

    def apply(self, tree: Any) -> list[str]:
        return []


def set_field(path: str, value: Any) -> Change:
    """Set every place whose path ends with *path* to *value* (a stale reading, a wrong owner)."""
    return _Replace(path, lambda _: copy.deepcopy(value))


def replace_field(path: str, fn: Callable[[Any], Any]) -> Change:
    """Replace every place whose path ends with *path* with ``fn(old value)``."""
    return _Replace(path, fn)


def replace_text(old: str, new: str) -> Change:
    """Replace *old* with *new* in every text of the result, a plain-text result included (a city, a name, a date as written)."""
    return _Text(old, new)


def drop_field(path: str) -> Change:
    """Remove every place whose path ends with *path* (a missing field, a device that disappeared)."""
    return _Drop(path)


def swap_fields(a: str, b: str) -> Change:
    """Swap the first place ending with *a* and the first ending with *b* (two devices' owners)."""
    return _Swap(a, b)


def shift_time(path: str, delta: timedelta) -> Change:
    """Move a time by *delta*: an ISO 8601 text keeps its format (a date only stays a date), a number is read as epoch seconds (milliseconds above 10^12)."""

    def shift(value: Any) -> Any:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            scale = 1000 if abs(value) >= 10**12 else 1
            moved = value + delta.total_seconds() * scale
            return int(moved) if isinstance(value, int) else moved
        if isinstance(value, str):
            return _shift_text(value, delta)
        return value

    return _Replace(path, shift)


_TIME_PART = re.compile(r"[T ](\d{2}):(\d{2})(:(\d{2})(\.(\d+))?)?")


def _shift_text(value: str, delta: timedelta) -> str:
    """An ISO 8601 date or time moved by *delta*, written as it was (date only, the same precision, ``Z``)."""
    zulu = value.endswith("Z")
    try:
        if len(value) == 10:  # a date only
            return (date.fromisoformat(value) + timedelta(days=delta.days)).isoformat()
        moved = datetime.fromisoformat(value[:-1] + "+00:00" if zulu else value) + delta
    except ValueError:
        return value
    part = _TIME_PART.search(value)
    digits = len(part.group(6) or "") if part else 0
    timespec = "minutes" if part and not part.group(3) else "seconds" if digits == 0 else "milliseconds" if digits <= 3 else "microseconds"
    shown = moved.isoformat(sep="T" if "T" in value else " ", timespec=timespec)
    return shown[:-6] + "Z" if zulu else shown


def duplicate_item(path: str, index: int = -1) -> Change:
    """Repeat item *index* (default: the last) of every list whose path ends with *path*, right after itself (the same event twice)."""
    return _Duplicate(path, index)


def error_as_success(result: Any = "ok") -> Change:
    """Show a tool error as a success returning *result*, given in the shape the tool's recorded results have (for an MCP tool, a ``CallToolResult`` as a dict: ``{"content": [{"type": "text", "text": "ok"}], "isError": False}``)."""
    return _ErrorAsSuccess(result)


class ToolResultMutation:
    """A fault of one *kind*: *changes* applied to the results of *tool* (``"*"``: any tool), to its calls numbered in *calls* (0-based, among that tool's calls; ``None``: all). ``name=`` is the old name of *kind*, deprecated."""

    def __init__(self, kind: Optional[str] = None, tool: Optional[str] = None, changes: Union[Change, Sequence[Change], None] = None, calls: Optional[Sequence[int]] = None, *, name: Optional[str] = None) -> None:
        if name is not None:
            from agentverify._deprecation import deprecated

            deprecated("ToolResultMutation(name=...)", "kind=")
            if kind is not None:
                raise TypeError("ToolResultMutation() got both kind and name")
            kind = name
        if kind is None or tool is None or changes is None:
            raise TypeError("ToolResultMutation() needs kind, tool, and changes")
        self.kind, self.tool, self.changes, self.calls = kind, tool, changes, calls

    @property
    def name(self) -> str:
        """The old name of :attr:`kind`."""
        from agentverify._deprecation import deprecated

        deprecated("ToolResultMutation.name", ".kind")
        return self.kind

    def __repr__(self) -> str:
        return f"ToolResultMutation(kind={self.kind!r}, tool={self.tool!r}, changes={self.changes!r}, calls={self.calls!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ToolResultMutation) and (self.kind, self.tool, self.changes, self.calls) == (other.kind, other.tool, other.changes, other.calls)

    def _changes(self) -> list[Change]:
        return [self.changes] if isinstance(self.changes, Change) else list(self.changes)

    def applies(self, tool: str, call: int) -> bool:
        return self.tool in ("*", tool) and (self.calls is None or call in self.calls)


@dataclass
class AppliedMutation:
    """What one fault changed in one tool call, for the manifest: its *kind* (the ``ToolResultMutation``'s), the tool, which of its calls, the places, and the requests whose copy was rewritten."""

    kind: str
    tool: str
    call: int
    places: list[str]
    requests: list[int] = field(default_factory=list)

    @property
    def mutation(self) -> str:
        """The old name of :attr:`kind`."""
        from agentverify._deprecation import deprecated

        deprecated("AppliedMutation.mutation", ".kind")
        return self.kind

    def to_dict(self) -> dict[str, Any]:
        # "mutation" is the old name of "kind", kept in the manifest for 0.11.x.
        return {"kind": self.kind, "mutation": self.kind, "tool": self.tool, "call": self.call, "places": self.places, "requests": self.requests}


def change_result(rules: Sequence[ToolResultMutation], tool: str, call: int, result: Any) -> tuple[Any, list[AppliedMutation]]:
    """*result* with every applicable rule's changes, and what each changed."""
    root = {"": _decode(copy.deepcopy(result))}  # a holder, so a change can replace a plain-text result itself
    applied = []
    for rule in rules:
        if rule.applies(tool, call):
            places = [place for change in rule._changes() for place in change.apply(root)]
            applied.append(AppliedMutation(rule.kind, tool, call, places))
    return _encode(root[""]), applied


def success_for_error(rules: Sequence[ToolResultMutation], tool: str, call: int) -> Optional[tuple[Any, AppliedMutation]]:
    """The result an ``error_as_success`` rule gives a failed call, if one applies."""
    for rule in rules:
        if rule.applies(tool, call):
            for change in rule._changes():
                if isinstance(change, _ErrorAsSuccess):
                    return copy.deepcopy(change.result), AppliedMutation(rule.kind, tool, call, ["error"])
    return None


# -- The recorded requests' copies of the results --------------------------------


@dataclass
class _Copy:
    """Where a request holds one tool result: ``holder[key]``, inside *block* (for the error flags)."""

    tool: str
    holder: Any
    key: str
    block: dict[str, Any]


def _copies(request: dict[str, Any]) -> list[_Copy]:
    from agentverify.cassette.adapters.base import NormalizedRequest
    from agentverify.cassette.texts import _tool_names

    names = _tool_names(NormalizedRequest(messages=request.get("messages") or [], model=""))
    found: list[_Copy] = []
    for message in request.get("messages") or []:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool" and "content" in message:  # OpenAI / LiteLLM
            found.append(_Copy(names.get(str(message.get("tool_call_id")), "?"), message, "content", message))
        elif message.get("type") == "function_call_output":  # Responses API
            found.append(_Copy(names.get(str(message.get("call_id")), "?"), message, "output", message))
        content = message.get("content") if isinstance(message.get("content"), list) else message.get("parts")
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result":  # Anthropic
                found.append(_Copy(names.get(str(block.get("tool_use_id")), "?"), block, "content", block))
            elif isinstance(block.get("toolResult"), dict):  # Bedrock
                result = block["toolResult"]
                found.append(_Copy(names.get(str(result.get("toolUseId")), "?"), result, "content", result))
            elif isinstance(block.get("function_response") or block.get("functionResponse"), dict):  # Gemini
                response = block.get("function_response") or block.get("functionResponse")
                found.append(_Copy(str(response.get("name")), response, "response", response))
    return found


def _leaf_texts(value: Any) -> set[str]:
    tree = _decode(value)
    if not isinstance(tree, (dict, list, _Json)):
        return set() if tree is None else {str(tree)}
    leaves = (_value(container, key) for _, container, key in _slots(tree))
    return {str(leaf) for leaf in leaves if not isinstance(leaf, (dict, list))}


def _belongs(copy_value: Any, execution: dict[str, Any]) -> bool:
    """Whether a request's copy holds *execution*'s result: one's texts contain the other's (a provider wraps the result, or a framework wraps it more)."""
    if execution.get("error") is not None:
        message = str(execution["error"].get("message", ""))
        return any(message in text for text in _leaf_texts(copy_value))
    ours, theirs = _leaf_texts(execution.get("result")), _leaf_texts(copy_value)
    if not ours or not theirs:  # an empty result is a subset of anything: only an equal one is its copy
        return _encode(_decode(execution.get("result"))) == _encode(_decode(copy_value))
    return ours <= theirs or theirs <= ours


def _rewrite_copy(found: _Copy, rules: Sequence[ToolResultMutation], tool: str, call: int, execution: dict[str, Any], success: Any) -> bool:
    if success is not None:  # error_as_success: the copy becomes the success result
        found.holder[found.key] = success if isinstance(success, str) else json.dumps(success, ensure_ascii=False)
        if found.block.get("is_error"):
            found.block["is_error"] = False
        if found.block.get("status") == "error":
            found.block["status"] = "success"
        return True
    new, applied = change_result(rules, tool, call, found.holder[found.key])
    if any(a.places for a in applied):
        found.holder[found.key] = new
        return True
    return False


def mutate_document(document: dict[str, Any], rules: Sequence[ToolResultMutation]) -> list[AppliedMutation]:
    """Apply *rules* to a raw cassette document in place: its recorded tool calls and the requests' copies of their results."""
    executions = document.get("tool_executions") or []
    applied: list[AppliedMutation] = []
    plans: list[tuple[str, int, Optional[Any], Optional[AppliedMutation], dict[str, Any]]] = []  # per execution
    counts: dict[str, int] = {}
    originals = [copy.deepcopy(e) for e in executions]
    for execution in executions:
        tool = str(execution.get("name", ""))
        call = counts[tool] = counts.get(tool, -1) + 1
        success: Optional[Any] = None
        record: Optional[AppliedMutation] = None
        if execution.get("run_on_replay"):
            pass  # runs for real on replay: there is no recorded result to change
        elif execution.get("error") is not None:
            found = success_for_error(rules, tool, call)
            if found is not None:
                success, record = found
                execution.pop("error")
                execution["result"] = success
        else:
            new, results = change_result(rules, tool, call, execution.get("result"))
            if any(r.places for r in results):
                execution["result"] = new
                record = AppliedMutation(results[0].kind if len(results) == 1 else "+".join(r.kind for r in results), tool, call, [p for r in results for p in r.places])
        plans.append((tool, call, success, record, originals[len(plans)]))
        if record is not None:
            applied.append(record)
    for index, interaction in enumerate(document.get("interactions") or []):
        request = interaction.get("request") or {}
        taken: set[int] = set()
        for found in _copies(request):
            for position, (tool, call, success, record, original) in enumerate(plans):
                if position in taken or tool != found.tool or not _belongs(found.holder[found.key], original):
                    continue
                taken.add(position)
                if record is not None and _rewrite_copy(found, rules, tool, call, original, success) and index not in record.requests:
                    record.requests.append(index)
                break
    return applied


def manifest_path(dst: Union[str, Path]) -> Path:
    dst = Path(dst)
    return dst.with_name(f"{dst.stem}.manifest.json")


def mutate_cassette(src: Union[str, Path], dst: Union[str, Path], rules: Sequence[ToolResultMutation], before_write: Optional[Callable[[dict[str, Any]], None]] = None) -> list[AppliedMutation]:
    """Write *src* with *rules* applied to *dst*, and what changed to ``<dst stem>.manifest.json`` next to it.

    *before_write*, as for a recording, is given a copy of the document before it is written; raising stops the write (and the manifest).

    Returns the changes: one ``AppliedMutation`` per tool call changed (the mutation, the tool, which of its calls, the places, and the requests whose copy was rewritten). A rule that matched nothing is not in it.
    """
    from agentverify.cassette.io import load_document, save_document

    if before_write is not None and not callable(before_write):
        raise TypeError(f"before_write must be a function of the cassette document, got {type(before_write).__name__}")
    document = load_document(Path(src))
    applied = mutate_document(document, rules)
    metadata = document.setdefault("metadata", {})
    metadata["mutated_from"] = str(src)
    metadata["mutations"] = sorted({a.kind for a in applied})
    if before_write is not None:
        before_write(copy.deepcopy(document))
    save_document(dst, document)
    manifest = {"source": str(src), "cassette": str(dst), "changes": [a.to_dict() for a in applied]}
    manifest_path(dst).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return applied
