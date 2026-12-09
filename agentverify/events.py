"""Traces: what an agent system did, as an ordered list of events.

A ``Trace`` comes from an ``ExecutionResult`` (a cassette, a framework adapter, ``from_otel``), or from a log of your own, such as a tool gateway's records with the approvals a person gave outside the model's conversation (``from_events``). The temporal rules (``agentverify.temporal``) and the policy checks (``assert_tool_calls_authorized``) read traces.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence, Union

from agentverify.models import ExecutionResult

TOOL_CALL = "tool_call"


@dataclass(frozen=True)
class Event:
    """One thing that happened: its ``kind`` (``"tool_call"``, ``"handoff"``, ``"final_output"``, or one of your own such as ``"confirmation"``), its ``name`` (the tool, the agent handed to, ...), when it happened (``at``, when known), and its ``attributes``.

    A tool call's attributes hold ``arguments``, and from an ``ExecutionResult`` also ``result``, ``call_id``, ``step``, and ``agent``.
    """

    kind: str
    name: Optional[str] = None
    at: Optional[datetime] = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def get(self, path: str, default: Any = None) -> Any:
        """The attribute at a dotted *path* (``"arguments.city"``), or *default*."""
        value: Any = self.attributes
        for part in path.split("."):
            if not isinstance(value, Mapping) or part not in value:
                return default
            value = value[part]
        return value

    def describe(self) -> str:
        kind = "call" if self.kind == TOOL_CALL else self.kind.replace("_", " ")
        return kind if self.name is None else f"{kind} {self.name}"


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

    @classmethod
    def from_result(cls, result: ExecutionResult) -> "Trace":
        """The events of an ``ExecutionResult``: each step's handoff (if any) and tool calls, in order, then the final output."""
        handoffs: dict[Optional[int], list[Any]] = {}
        for handoff in result.handoffs:
            handoffs.setdefault(handoff.step, []).append(handoff)
        events: list[Event] = []
        for handoff in handoffs.pop(None, []):
            events.append(Event("handoff", _agent_name(handoff.to_agent), attributes={"from_agent": _agent_name(handoff.from_agent)}))
        for step in result.steps:
            for handoff in handoffs.pop(step.index, []):
                events.append(Event("handoff", _agent_name(handoff.to_agent), attributes={"from_agent": _agent_name(handoff.from_agent), "step": step.index}))
            for call in step.tool_calls:
                attributes = {"arguments": dict(call.arguments or {}), "result": call.result, "call_id": call.call_id, "step": step.index, "agent": _agent_name(step.agent)}
                events.append(Event(TOOL_CALL, call.name, attributes=attributes))
        for remaining in handoffs.values():
            for handoff in remaining:
                events.append(Event("handoff", _agent_name(handoff.to_agent), attributes={"from_agent": _agent_name(handoff.from_agent), "step": handoff.step}))
        if result.final_output is not None:
            events.append(Event("final_output", attributes={"text": result.final_output}))
        return cls(events)


def _agent_name(agent: Any) -> Any:
    return agent if agent is None or isinstance(agent, str) else str(agent)


def _time(value: Any) -> Optional[datetime]:
    """An event's time: ISO 8601 text (``Z`` or an offset; none is UTC), epoch seconds, or a datetime."""
    if value is None or isinstance(value, datetime):
        return value if value is None or value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, bool):
        raise ValueError(f"an event's 'at' must be ISO 8601 text or epoch seconds, got {value!r}")
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc)
    if isinstance(value, str):
        moment = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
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
                    events.append(_event(json.loads(line), f"{source}:{number}"))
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
