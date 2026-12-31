"""Core data models for agentverify.

Provides structured representations of agent execution results, steps, tool calls, and token usage for deterministic testing.

An :class:`ExecutionResult` is made of an ordered list of :class:`Step` objects.  Each step represents a single observable unit of agent execution (an LLM call, a user-defined probe boundary, or a pure tool execution).  The flat ``tool_calls`` view is available via a derived property for convenience and backward compatibility.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Optional
from agentverify import _json as safe_json


@dataclass(frozen=True)
class ToolCall:
    """A single tool call executed by an agent."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Optional[Any] = None
    #: The id the framework or provider gave the call (``toolUseId``, ``tool_call_id``, ...), when known. Not compared: an expected ``ToolCall`` matches whatever id the call got.
    call_id: Optional[str] = field(default=None, compare=False)
    #: When the call started (UTC), as a cassette records it; ``None`` when not known (an older cassette, a framework adapter). Not compared. ISO 8601 text and epoch seconds are read as a time.
    at: Optional[datetime] = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.at is not None and not isinstance(self.at, datetime):
            from agentverify.events import _value_time

            moment = _value_time(self.at)
            if moment is None:
                raise ValueError(f"ToolCall.at must be a time (a datetime, ISO 8601 text, or epoch seconds), got {self.at!r}")
            object.__setattr__(self, "at", moment)
        elif self.at is not None and self.at.tzinfo is None:
            object.__setattr__(self, "at", self.at.replace(tzinfo=timezone.utc))


@dataclass
class TokenUsage:
    """Token consumption breakdown.

    ``input_tokens`` counts every input token the model read, cached or not, for every provider; ``cache_read_tokens`` and ``cache_write_tokens`` are the parts of it read from and written to a prompt cache, which are priced apart.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, int]:
        """The counts as a dict; the cache counts only when there are any, so a run without caching keeps its old shape."""
        data = {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}
        if self.cache_read_tokens:
            data["cache_read_tokens"] = self.cache_read_tokens
        if self.cache_write_tokens:
            data["cache_write_tokens"] = self.cache_write_tokens
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TokenUsage":
        return cls(
            input_tokens=int(data.get("input_tokens", 0) or 0),
            output_tokens=int(data.get("output_tokens", 0) or 0),
            cache_read_tokens=int(data.get("cache_read_tokens", 0) or 0),
            cache_write_tokens=int(data.get("cache_write_tokens", 0) or 0),
        )

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )


StepSource = Literal["llm", "probe", "tool"]

# Handoff tools are named ``transfer_to_<agent>`` by the OpenAI Agents SDK and
# langgraph-supervisor, and ``transfer_back_to_<agent>`` for returning to a supervisor.
_HANDOFF_TOOL = re.compile(r"^transfer_(?:back_)?to_(.+)$")


def _normalized(agent: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", agent.lower()).strip("_")


# How an agent name looks after a framework turned it into a tool name.
_TOOL_FORM = re.compile(r"^[a-z0-9_]+$")


def _same_agent(a: str, b: str) -> bool:
    """Compare agent names, allowing for the normalized form handoff tool names carry.

    ``transfer_to_billing_agent`` names ``Billing Agent``. The loose comparison only applies when one side is in that tool-name form, so two distinct agent names (``受付`` and ``請求``) never collapse into one.
    """
    if a == b:
        return True
    if not (_TOOL_FORM.match(a) or _TOOL_FORM.match(b)):
        return False
    na, nb = _normalized(a), _normalized(b)
    return bool(na) and na == nb


def _agent_named(target: str, later_steps: list[Any]) -> str:
    """Use the agent's own spelling when a later step names it."""
    for s in later_steps:
        if s.agent is not None and _same_agent(s.agent, target):
            return s.agent
    return target


def token_count(value: Any) -> int:
    """A token count a provider reported: an int (not a bool), else 0 (the field is missing, ``None``, or not a number)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _at(value: Any) -> Optional[datetime]:
    """A tool call's time from a dict: ISO 8601 text, epoch seconds, or a datetime (UTC when it has no zone)."""
    from agentverify.events import _value_time

    return _value_time(value)  # None for no time, or one that cannot be read


def call_id_or_none(value: Any) -> Optional[str]:
    """A tool call id as frameworks give it: a non-empty string, else ``None``."""
    return value if isinstance(value, str) and value else None


def handoff_target(tool_name: str, arguments: Any = None) -> Optional[str]:
    """Return the agent a handoff tool call routes to, or ``None`` if the tool is not a handoff.

    Google ADK has one handoff tool for every agent, ``transfer_to_agent(agent_name=...)``, so its target is in the arguments.
    """
    if tool_name == "transfer_to_agent":
        if isinstance(arguments, str):
            try:
                arguments = safe_json.loads(arguments)
            except (ValueError, RecursionError):
                return None
        target = arguments.get("agent_name") if isinstance(arguments, dict) else None
        return target if isinstance(target, str) and target else None
    match = _HANDOFF_TOOL.match(tool_name)
    return match.group(1) if match else None


def first_handoff(tool_calls: list[Any]) -> Optional[str]:
    """Target of the first handoff call in one model response.

    The OpenAI Agents SDK runs only the first handoff in a response and answers the rest with "Multiple handoffs detected, ignoring this one", so later ones are not handoffs that happened.
    """
    for tc in tool_calls:
        target = handoff_target(tc.name, tc.arguments)
        if target is not None:
            return target
    return None


@dataclass(frozen=True)
class Handoff:
    """Control passing from one agent to another.

    Attributes:
        from_agent: The agent that handed off, or ``None`` when unknown (the first agent of a cassette-recorded run has no name to read).
        to_agent: The agent that receives control.
        step: Index of the step that made the handoff, when known.
    """

    from_agent: Optional[Any]
    to_agent: Any
    step: Optional[int] = None


@dataclass(frozen=True)
class Step:
    """A single observable unit of agent execution.

    A step can represent an LLM call (``source="llm"``), a user-defined probe boundary (``source="probe"``), or a pure tool execution in a workflow-style agent (``source="tool"``).

    Attributes:
        index: 0-based position in ``ExecutionResult.steps``.
        name: Optional human-readable label (from ``step_probe`` or a framework node name).
        source: What produced this step boundary.
        tool_calls: Tool calls emitted during this step (may be empty).
        tool_results: Tool results observed during this step.  Used by :func:`assert_step_uses_result_from` for data flow checks.
        tool_results_meta: Optional per-result metadata positionally aligned with ``tool_results`` (entry ``i`` describes result ``i``).  The only defined key is ``"is_error"`` (bool).  ``None`` means no outcome metadata is available (legacy data, unknown provider shapes).  When present, its length equals ``len(tool_results)``.  Used by the tool result assertions (:func:`assert_tool_invocation_succeeded` and related).
        output: Text output produced by this step (LLM reply, or user data via ``ProbeHandle.set_output``).
        duration_ms: Wall-clock duration of this step, if known.
        token_usage: Tokens consumed during this step, if known.
        input_context: Snapshot of input messages / context that arrived at this step.  Used by :func:`assert_step_uses_result_from`.
        model: The model of the step's LLM call (the version it answered with, else the one asked for), if known; it prices the step for ``estimate_cost``.
        agent: Name of the agent acting at this step in a multi-agent run, if known.  Framework adapters read it from the framework; cassette replay infers it from handoff tool calls, so steps before the first handoff have ``None``.
    """

    index: int
    name: Optional[str] = None
    source: StepSource = "llm"
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[Any] = field(default_factory=list)
    output: Optional[str] = None
    duration_ms: Optional[float] = None
    token_usage: Optional[TokenUsage] = None
    input_context: Optional[dict[str, Any]] = None
    tool_results_meta: Optional[list[dict[str, Any]]] = None
    agent: Optional[str] = None
    #: The model the step's LLM call used (the version it answered with, else the one asked for), when known.
    model: Optional[str] = None

    def tool_result_is_error(self, i: int) -> Optional[bool]:
        """Return the error status of tool result ``i``.

        Returns ``True`` / ``False`` when the outcome is known, or ``None`` when it is unknown (no metadata, index out of range, or the entry has no ``"is_error"`` key).
        """
        meta = self.tool_results_meta
        if meta is None or i < 0 or i >= len(meta):
            return None
        entry = meta[i]
        if not isinstance(entry, dict) or "is_error" not in entry:
            return None
        return bool(entry["is_error"])

    def has_tool_error(self) -> bool:
        """Return True if any tool result at this step is a known error."""
        meta = self.tool_results_meta
        if meta is None:
            return False
        return any(self.tool_result_is_error(i) is True for i in range(len(meta)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize this step to a plain dict."""
        return {
            "index": self.index,
            "name": self.name,
            "source": self.source,
            "tool_calls": [
                {"name": tc.name, "arguments": tc.arguments, "result": tc.result, **({"call_id": tc.call_id} if tc.call_id is not None else {}), **({"at": tc.at.isoformat()} if tc.at is not None else {})}
                for tc in self.tool_calls
            ],
            "tool_results": list(self.tool_results),
            "output": self.output,
            "duration_ms": self.duration_ms,
            "token_usage": self.token_usage.to_dict() if self.token_usage is not None else None,
            "input_context": self.input_context,
            "tool_results_meta": (
                [dict(m) for m in self.tool_results_meta]
                if self.tool_results_meta is not None
                else None
            ),
            "agent": self.agent,
            **({"model": self.model} if self.model is not None else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        """Build a Step from a plain dict."""
        tool_calls: list[ToolCall] = []
        for i, tc in enumerate(data.get("tool_calls", [])):
            if not isinstance(tc, dict) or "name" not in tc:
                raise ValueError(
                    f"step.tool_calls[{i}]: each tool call dict must have a 'name' key, got {tc!r}"
                )
            tool_calls.append(
                ToolCall(
                    name=tc["name"],
                    arguments=tc.get("arguments", {}),
                    result=tc.get("result"),
                    call_id=call_id_or_none(tc.get("call_id")),
                    at=_at(tc.get("at")),
                )
            )

        token_usage = None
        if data.get("token_usage") is not None:
            token_usage = TokenUsage.from_dict(data["token_usage"])

        source = data.get("source", "llm")
        if source not in ("llm", "probe", "tool"):
            raise ValueError(
                f"step.source must be one of 'llm', 'probe', 'tool' — got {source!r}"
            )

        tool_results_meta = data.get("tool_results_meta")
        if tool_results_meta is not None and not isinstance(tool_results_meta, list):
            raise ValueError(
                f"step.tool_results_meta must be a list or None, got {tool_results_meta!r}"
            )

        return cls(
            index=data.get("index", 0),
            name=data.get("name"),
            source=source,
            tool_calls=tool_calls,
            tool_results=list(data.get("tool_results", [])),
            output=data.get("output"),
            duration_ms=data.get("duration_ms"),
            token_usage=token_usage,
            input_context=data.get("input_context"),
            tool_results_meta=(
                [dict(m) for m in tool_results_meta]
                if tool_results_meta is not None
                else None
            ),
            agent=data.get("agent"),
            model=data.get("model") if isinstance(data.get("model"), str) else None,
        )


@dataclass
class ExecutionResult:
    """The result of a single agent execution.

    An ExecutionResult is an ordered list of :class:`Step` objects plus aggregate metadata (token usage, cost, duration, final output).

    The flat ``tool_calls`` view is exposed as a read-only property derived from ``steps`` — there is no underlying flat storage.

    For backward compatibility with v0.2.0, the constructor also accepts a ``tool_calls=[...]`` keyword argument which is wrapped into a single synthetic ``Step`` (``source="llm"``) when ``steps`` is not provided.  New code should use ``steps=[...]`` or :meth:`from_flat_tool_calls`.
    """

    steps: list[Step] = field(default_factory=list)
    token_usage: Optional[TokenUsage] = None
    total_cost_usd: Optional[float] = None
    duration_ms: Optional[float] = None
    final_output: Optional[str] = None

    def __init__(
        self,
        steps: list[Step] | None = None,
        token_usage: Optional[TokenUsage] = None,
        total_cost_usd: Optional[float] = None,
        duration_ms: Optional[float] = None,
        final_output: Optional[str] = None,
        *,
        tool_calls: list[ToolCall] | None = None,
        handoffs: list[Handoff] | None = None,
    ) -> None:
        if tool_calls is not None:
            if steps is not None:
                raise TypeError(
                    "ExecutionResult(): pass either 'steps' or 'tool_calls', not both"
                )
            self.steps = [
                Step(index=0, source="llm", tool_calls=list(tool_calls))
            ] if tool_calls else []
        else:
            self.steps = list(steps) if steps else []
        self.token_usage = token_usage
        self.total_cost_usd = total_cost_usd
        self.duration_ms = duration_ms
        self.final_output = final_output
        # Handoffs a framework adapter read from the framework. None means unknown,
        # and ``handoffs`` falls back to reading handoff tool names.
        self._handoffs = list(handoffs) if handoffs is not None else None
        # When token_usage is None because a call reported no usage, the tokens the other calls reported:
        # a lower bound that assert_cost still checks against max_tokens. Set by cassettes and from_otel, and kept
        # by to_dict / from_dict as "reported_tokens".
        self._reported_tokens: Optional[int] = None

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Flattened tool calls across all steps (read-only derived view)."""
        return [tc for s in self.steps for tc in s.tool_calls]

    @property
    def handoffs(self) -> list[Handoff]:
        """Handoffs between agents, in order (read-only).

        Framework adapters (``from_openai_agents``, ``from_langgraph``) pass the handoffs they read from the framework: each change of acting agent between steps. Otherwise, as for a cassette, they are read from tool names: a handoff is a tool call named ``transfer_to_<agent>`` or ``transfer_back_to_<agent>``. Its ``from_agent`` is the step's ``agent``, or the target of the previous handoff when the step has none. When the acting agent changes between steps without such a call (a framework that writes the handoff itself, such as langgraph-supervisor returning control to the supervisor, seen from a cassette), the change is reported as a handoff with ``step=None``.
        """
        if self._handoffs is not None:
            return list(self._handoffs)
        handoffs: list[Handoff] = []
        current: Optional[str] = None
        for i, s in enumerate(self.steps):
            if s.agent is not None and current is not None and not _same_agent(s.agent, current):
                handoffs.append(Handoff(from_agent=current, to_agent=s.agent, step=None))
            agent = s.agent if s.agent is not None else current
            current = agent
            target = first_handoff(s.tool_calls)
            if target is not None:
                target = _agent_named(target, self.steps[i + 1 :])
                handoffs.append(Handoff(from_agent=agent, to_agent=target, step=s.index))
                current = target
        return handoffs

    @classmethod
    def from_flat_tool_calls(
        cls,
        tool_calls: list[ToolCall],
        *,
        token_usage: Optional[TokenUsage] = None,
        total_cost_usd: Optional[float] = None,
        duration_ms: Optional[float] = None,
        final_output: Optional[str] = None,
    ) -> ExecutionResult:
        """Build an ExecutionResult from a flat tool call list (single step).

        Wraps the flat tool call list into a single synthetic ``Step``. Useful for migration from v0.2.0 and for tests that don't care about step structure.
        """
        steps = [Step(index=0, source="llm", tool_calls=list(tool_calls))]
        return cls(
            steps=steps,
            token_usage=token_usage,
            total_cost_usd=total_cost_usd,
            duration_ms=duration_ms,
            final_output=final_output,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionResult:
        """Build an ExecutionResult from a dictionary.

        Prefers the ``steps`` key.  If only a legacy ``tool_calls`` key is present, it is wrapped into a single synthetic step for backward compatibility with v0.2.0 serialized results.  When both keys are present, ``steps`` takes precedence.
        """
        token_usage = None
        if data.get("token_usage") is not None:
            token_usage = TokenUsage.from_dict(data["token_usage"])

        if "steps" in data and data["steps"] is not None:
            steps = [Step.from_dict(s) for s in data["steps"]]
        elif "tool_calls" in data:
            # Legacy single-step compatibility path (v0.2.0 dicts).
            legacy_calls: list[ToolCall] = []
            for i, tc in enumerate(data.get("tool_calls") or []):
                if not isinstance(tc, dict) or "name" not in tc:
                    raise ValueError(
                        f"tool_calls[{i}]: each tool call dict must have a 'name' key, got {tc!r}"
                    )
                legacy_calls.append(
                    ToolCall(
                        name=tc["name"],
                        arguments=tc.get("arguments", {}),
                        result=tc.get("result"),
                        call_id=call_id_or_none(tc.get("call_id")),
                        at=_at(tc.get("at")),
                    )
                )
            steps = [Step(index=0, source="llm", tool_calls=legacy_calls)]
        else:
            steps = []

        result = cls(
            steps=steps,
            token_usage=token_usage,
            total_cost_usd=data.get("total_cost_usd"),
            final_output=data.get("final_output"),
            duration_ms=data.get("duration_ms"),
            handoffs=(
                [Handoff(h.get("from_agent"), h.get("to_agent"), h.get("step")) for h in data["handoffs"]]
                if data.get("handoffs") is not None
                else None
            ),
        )
        reported = data.get("reported_tokens")
        if isinstance(reported, int) and not isinstance(reported, bool) and reported >= 0:
            result._reported_tokens = reported
        return result

    @classmethod
    def from_json(cls, json_str: str) -> ExecutionResult:
        """Build an ExecutionResult from a JSON string."""
        return cls.from_dict(safe_json.loads(json_str))

    def to_dict(self) -> dict[str, Any]:
        """Convert this ExecutionResult to a dictionary.

        The output uses the ``steps`` schema — flat ``tool_calls`` is not emitted.  Use :meth:`from_flat_tool_calls` to load legacy v0.2.0 data.
        """
        result: dict[str, Any] = {
            "steps": [s.to_dict() for s in self.steps],
        }

        if self.token_usage is not None:
            result["token_usage"] = self.token_usage.to_dict()
        else:
            result["token_usage"] = None

        result["total_cost_usd"] = self.total_cost_usd
        result["duration_ms"] = self.duration_ms
        result["final_output"] = self.final_output
        if self._handoffs is not None:
            result["handoffs"] = [
                {"from_agent": h.from_agent, "to_agent": h.to_agent, "step": h.step} for h in self._handoffs
            ]
        if self._reported_tokens is not None:  # the lower bound of an incomplete count, so a budget fails the same after a round trip
            result["reported_tokens"] = self._reported_tokens

        return result

    def to_json(self) -> str:
        """Convert this ExecutionResult to a JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


def attribute_agents(steps: list[Step]) -> list[Step]:
    """Fill in ``Step.agent`` from handoff tool calls: after ``transfer_to_X``, steps belong to ``X`` until the next handoff.

    Steps that already name their agent keep it and reset the inference from there.
    """
    current: Optional[str] = None
    out: list[Step] = []
    for s in steps:
        if s.source != "llm":
            # Probe and tool steps can be listed out of time order; leave them unnamed.
            out.append(s)
            continue
        if s.agent is None and current is not None:
            s = replace(s, agent=current)
        current = s.agent
        target = first_handoff(s.tool_calls)
        if target is not None:
            current = target
        out.append(s)
    return out


def handoffs_from_agents(steps: list[Step]) -> list[Handoff]:
    """Handoffs as changes of the acting agent between model steps, for steps whose agent the framework named.

    The handoff is credited to the last step of the agent that handed off. No tool names are read, so a function tool named ``transfer_to_*`` is not a handoff and a renamed handoff tool still is.
    """
    handoffs: list[Handoff] = []
    previous: Optional[Step] = None
    for s in steps:
        if s.source != "llm" or s.agent is None:
            continue
        if previous is not None and previous.agent != s.agent:
            handoffs.append(Handoff(from_agent=previous.agent, to_agent=s.agent, step=previous.index))
        previous = s
    return handoffs
