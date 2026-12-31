"""Traces: what an agent system did, as an ordered list of events.

A ``Trace`` comes from an ``ExecutionResult`` (a cassette, a framework adapter, ``from_otel``), or from a log of your own, such as a tool gateway's records with the approvals a person gave outside the model's conversation (``from_events``). The temporal rules (``agentverify.temporal``) and the policy checks (``assert_tool_calls_authorized``) read traces.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence, Union

from agentverify.models import ExecutionResult
from agentverify import _json as safe_json

TOOL_CALL = "tool_call"


@dataclass(frozen=True)
class Event:
    """One thing that happened: its ``kind`` (``"tool_call"``, ``"handoff"``, ``"final_output"``, or one of your own such as ``"confirmation"``), its ``name`` (the tool, the agent handed to, ...), when it happened (``at``, when known), and its ``attributes``.

    A tool call's attributes hold ``arguments``, and from an ``ExecutionResult`` also ``result``, ``error`` (``True`` when the call failed, ``None`` when not known), ``call_id``, ``step``, and ``agent``.
    """

    kind: str
    name: Optional[str] = None
    at: Optional[datetime] = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "at", _time(self.at))  # a time without a zone is UTC, as in from_events

    def get(self, path: str, default: Any = None) -> Any:
        """The attribute at a dotted *path* (``"arguments.city"``, ``"result.status"``), with ``[n]`` for the n-th item of a list (``"result.items[0].status"``), or *default*. JSON text on the way (a tool result recorded as text) is read as the value it holds."""
        value: Any = self.attributes
        try:
            segments = _path(path)
        except ValueError:
            return default  # rules check their paths when they are written; a lookup only reads
        for (key, indexes), segment in zip(segments, path.split(".")):
            value = _json_value(value)
            if not isinstance(value, Mapping):
                return default
            if segment in value:  # a key that holds brackets itself (tags[], items[0]) is read as it is
                value = value[segment]
                continue
            if key not in value:
                return default
            value = value[key]
            for index in indexes:
                value = _json_value(value)
                if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not -len(value) <= index < len(value):
                    return default
                value = value[index]
        return value

    def describe(self) -> str:
        kind = "call" if self.kind == TOOL_CALL else self.kind.replace("_", " ")
        return kind if self.name is None else f"{kind} {self.name}"


_SEGMENT = re.compile(r"([^\[\]]+)((?:\[-?\d+\])+)")


@functools.lru_cache(maxsize=1024)
def _path(path: str) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """The segments of a dotted path, each a key and the list indexes after it: ``"result.items[0].status"`` is ``(("result", ()), ("items", (0,)), ("status", ()))``. A segment that is not a key and indexes (``tags[]``) is a key as it is.

    Raises:
        ValueError: For an empty segment (``a..b``, a leading or trailing dot) and for ``[*]``, which is not supported yet.
    """
    if "[*]" in path:
        raise ValueError(f"{path!r}: [*] (any item of a list) is not supported yet; name the item, as [0]")
    segments = path.split(".")
    if not all(segments):
        raise ValueError(f"{path!r} is not a dotted path such as 'result.items[0].status'")
    parsed = []
    for segment in segments:
        match = _SEGMENT.fullmatch(segment)
        parsed.append((match.group(1), tuple(int(i) for i in re.findall(r"-?\d+", match.group(2)))) if match else (segment, ()))
    return tuple(parsed)


def _check_path(path: str) -> str:
    """*path*, once it is known to be a path ``Event.get`` reads (raises ``ValueError`` otherwise)."""
    _path(path)
    return path


def _json_value(value: Any) -> Any:
    if isinstance(value, str) and value[:1] in ("{", "["):
        try:
            return safe_json.loads(value)
        except (ValueError, RecursionError):  # nesting too deep to parse: keep the text
            return value
    return value


class Trace(Sequence[Event]):
    """An ordered list of events."""

    def __init__(self, events: Iterable[Event] = ()) -> None:
        self.events: list[Event] = list(events)

    def __getitem__(self, index: Any) -> Any:
        return self.events[index]

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self.events)

    def __repr__(self) -> str:
        return f"Trace({len(self.events)} events)"

    def matching(self, pattern: Any) -> list[Event]:
        """The events that *pattern* (``call(...)`` or ``event(...)`` from ``agentverify.temporal``) matches, in trace order: ``len(trace.matching(event("final_output"))) == 1``. (``count``, as on any sequence, counts equal events instead.)"""
        from agentverify.temporal import Pattern

        if not isinstance(pattern, Pattern):
            raise TypeError(f"matching takes a pattern from agentverify.temporal, such as call(...) or event(...), got {type(pattern).__name__}")
        return [e for e in self.events if pattern.matches(e)]

    @classmethod
    def from_result(cls, result: ExecutionResult, outputs: bool = False) -> "Trace":
        """The events of an ``ExecutionResult``: each step's tool calls, each handoff where it happened, then the final output.

        With *outputs*, each model step's text is a ``model_output`` event too (with ``text``, ``step``, ``agent``, and ``tool_calls``, the number of tool calls the step made), before that step's tool calls, so a rule can see a tool called after the model already answered: ``never_after(event("model_output", tool_calls=0), call())``, since a step that calls tools may start with a preamble such as "Let me look." The final output stays the last event either way. ``assert_trajectory`` and ``check_trajectory`` read an ``ExecutionResult`` without them, so pass ``Trace.from_result(result, outputs=True)`` to use them.

        A handoff credited to a step (a ``transfer_to_*`` call, or the last step of the agent handing off) comes after that step's tool calls; one between steps (``step=None``, the acting agent changed) comes before the first step of the agent it handed to.
        """
        from agentverify.models import _same_agent

        steps = list(result.steps)
        position = {step.index: i for i, step in enumerate(steps)}
        before: dict[int, list[Event]] = {}
        after: dict[int, list[Event]] = {}
        trailing: list[Event] = []
        cursor = 0
        for handoff in result.handoffs:
            attributes = {"from_agent": _agent_name(handoff.from_agent), "step": handoff.step}
            entry = Event("handoff", _agent_name(handoff.to_agent), attributes=attributes)
            giver, taker = _agent_name(handoff.from_agent), _agent_name(handoff.to_agent)
            if handoff.step in position:
                # After the credited step, and after any later steps the handing agent still ran (its tool steps).
                at = position[handoff.step]
                while at + 1 < len(steps) and giver is not None and _agent_name(steps[at + 1].agent) == giver:
                    at += 1
                after.setdefault(at, []).append(entry)
                cursor = at + 1
                continue
            target = None if not isinstance(taker, str) else next((i for i in range(cursor, len(steps)) if isinstance(_agent_name(steps[i].agent), str) and _same_agent(_agent_name(steps[i].agent), taker)), None)
            if target is None:
                trailing.append(entry)
            else:
                before.setdefault(target, []).append(entry)
                cursor = target
        events: list[Event] = []
        for i, step in enumerate(steps):
            events.extend(before.get(i, []))
            if outputs and step.source == "llm" and step.output:
                events.append(Event("model_output", attributes={"text": step.output, "step": step.index, "agent": _agent_name(step.agent), "tool_calls": len(step.tool_calls)}))
            for number, call in enumerate(step.tool_calls):
                # A cassette and most adapters keep a step's results in tool_results, in the order of its calls.
                outcome = call.result if call.result is not None or number >= len(step.tool_results) else step.tool_results[number]
                attributes = {"arguments": dict(call.arguments or {}), "result": outcome, "error": step.tool_result_is_error(number), "call_id": call.call_id, "step": step.index, "agent": _agent_name(step.agent)}
                events.append(Event(TOOL_CALL, call.name, at=call.at, attributes=attributes))
            events.extend(after.get(i, []))
        events.extend(trailing)
        if result.final_output is not None:
            events.append(Event("final_output", attributes={"text": result.final_output}))
        return cls(events)


def _agent_name(agent: Any) -> Any:
    return agent if agent is None or isinstance(agent, str) else str(agent)


_ISO = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2})(?::(\d{2})(?:[.,](\d+))?)?\s*(Z|z|[+-]\d{2}:?\d{2})?)?$")


def _iso(text: str) -> str:
    """ISO 8601 as every supported Python reads it: any number of fraction digits, ``Z``, ``+0900``, a space before the time. A zone or a fraction needs a time (and a fraction, seconds)."""
    match = _ISO.match(text.strip())
    if not match:
        raise ValueError(f"an event's 'at' must be ISO 8601 text or epoch seconds, got {text!r}")
    day, clock, seconds, fraction, zone = match.groups()
    if clock is None:
        return day
    clock = f"{clock}:{seconds or '00'}"
    fraction = f".{(fraction + '000000')[:6]}" if fraction else ""
    zone = "" if zone is None else "+00:00" if zone in "Zz" else zone if ":" in zone else f"{zone[:3]}:{zone[3:]}"
    return f"{day}T{clock}{fraction}{zone}"


def _parse_time(text: str) -> datetime:
    """``datetime.fromisoformat`` first (which reads more forms from Python 3.11), then the forms every supported Python reads."""
    if re.match(r"^\d{4}-\d{2}-\d{2}\s*[+-]", text):  # a zone with no time: fromisoformat would read the zone as a time
        raise ValueError(f"an event's 'at' with a zone needs a time, got {text!r}")
    try:
        return datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text)
    except ValueError:
        return datetime.fromisoformat(_iso(text))


def _value_time(value: Any) -> Optional[datetime]:
    """A time held in an attribute, for the comparison matchers and ``AGE_AT_MOST``: a ``datetime``, epoch seconds, or extended ISO 8601 text (``2026-12-10T10:00:00Z``; not the compact ``20261210`` that some Pythons read, so a digit-only id is never a time). ``None`` when it is none of these."""
    if isinstance(value, bool):
        return None
    try:
        if isinstance(value, str):
            moment = datetime.fromisoformat(_iso(value))
            return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
        if isinstance(value, (int, float, datetime)):
            return _time(value)
    except (ValueError, OverflowError, OSError):
        return None
    return None


def _time(value: Any) -> Optional[datetime]:
    """An event's time: ISO 8601 text (``Z`` or an offset; none is UTC), epoch seconds, or a datetime."""
    if value is None or isinstance(value, datetime):
        return value if value is None or value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, bool):
        raise ValueError(f"an event's 'at' must be ISO 8601 text or epoch seconds, got {value!r}")
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc)
    if isinstance(value, str):
        moment = _parse_time(value)
        return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    raise ValueError(f"an event's 'at' must be ISO 8601 text or epoch seconds, got {type(value).__name__}")


def _event(data: Mapping[str, Any], where: str) -> Event:
    if not isinstance(data, Mapping) or not isinstance(data.get("kind"), str):
        raise ValueError(f"{where}: an event is an object with a 'kind' (and optionally 'name', 'at', and attributes)")
    attributes = {k: v for k, v in data.items() if k not in ("kind", "name", "at")}
    return Event(data["kind"], data.get("name"), _time(data.get("at")), attributes)


def from_events(source: Union[str, Path, Iterable[Mapping[str, Any]]]) -> Trace:
    """A trace from a log of your own: a JSON Lines file, or the events as dicts.

    Each event is ``{"kind": ..., "name": ..., "at": ..., ...attributes}``: ``kind`` is required, ``at`` is ISO 8601 text or epoch seconds, and every other key is an attribute. A tool call is ``{"kind": "tool_call", "name": "door.lock", "arguments": {...}, ...}``.
    """
    if isinstance(source, (str, Path)):
        events = []
        with Path(source).open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, start=1):
                if line.strip():
                    events.append(_event(safe_json.loads(line), f"{source}:{number}"))
        return Trace(events)
    return Trace(_event(data, f"event {index}") for index, data in enumerate(source))


def as_trace(source: Any) -> Trace:
    """*source* as a trace: a ``Trace``, an ``ExecutionResult``, a JSON Lines path, or events (``Event`` objects or dicts)."""
    if isinstance(source, Trace):
        return source
    if isinstance(source, ExecutionResult):
        return Trace.from_result(source)
    if isinstance(source, (str, Path)):
        return from_events(source)
    if isinstance(source, Iterable):
        items = list(source)
        if all(isinstance(item, Event) for item in items):
            return Trace(items)
        return from_events(items)
    raise TypeError(f"expected a Trace, an ExecutionResult, a JSON Lines path, or events; got {type(source).__name__}")
