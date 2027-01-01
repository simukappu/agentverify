"""Custom exception classes for agentverify.

All exceptions inherit from AssertionError so that pytest recognizes them as assertion failures and integrates them into standard test failure reports.
"""

from __future__ import annotations

from typing import Any


class AgentVerifyError(AssertionError):
    """Base exception for all agentverify assertion failures."""

    pass


class ToolCallSequenceError(AgentVerifyError):
    """Raised when the tool call sequence does not match the expected sequence."""

    def __init__(
        self,
        expected: list[Any],
        actual: list[Any],
        first_mismatch_index: int,
        step_index: int | None = None,
        step_name: str | None = None,
    ) -> None:
        self.expected = expected
        self.actual = actual
        self.first_mismatch_index = first_mismatch_index
        self.step_index = step_index
        self.step_name = step_name
        super().__init__(self._build_message())

    def _format_tool_call(self, tc: Any) -> str:
        """Format a single tool call for display."""
        name = getattr(tc, "name", str(tc))
        args = getattr(tc, "arguments", {})
        if args:
            args_str = ", ".join(f'{k}="{v}"' if isinstance(v, str) else f"{k}={v}" for k, v in args.items())
            return f"{name}({args_str})"
        return f"{name}()"

    def _build_message(self) -> str:
        idx = self.first_mismatch_index
        header = f"Tool call sequence mismatch at index {idx}"
        if self.step_index is not None or self.step_name is not None:
            parts: list[str] = []
            if self.step_index is not None:
                parts.append(f"step {self.step_index}")
            if self.step_name is not None:
                parts.append(f"name={self.step_name!r}")
            header = f"Tool call sequence mismatch at index {idx} ({', '.join(parts)})"
        lines = [header, ""]

        lines.append("Expected:")
        for i, tc in enumerate(self.expected):
            marker = "     ← first mismatch" if i == idx else ""
            lines.append(f"  [{i}] {self._format_tool_call(tc)}{marker}")

        lines.append("")
        lines.append("Actual:")
        for i, tc in enumerate(self.actual):
            marker = "  ← actual" if i == idx else ""
            lines.append(f"  [{i}] {self._format_tool_call(tc)}{marker}")

        return "\n".join(lines)


class CostBudgetError(AgentVerifyError):
    """Raised when token or cost budget is exceeded."""

    def __init__(
        self,
        actual: int | float,
        limit: int | float,
        exceeded_by: int | float,
        message: str | None = None,
    ) -> None:
        self.actual = actual
        self.limit = limit
        self.exceeded_by = exceeded_by
        self._custom_message = message
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        if self._custom_message:
            return self._custom_message
        if isinstance(self.actual, float) or isinstance(self.limit, float):
            # Cost in USD
            pct = (self.exceeded_by / self.limit * 100) if self.limit else 0
            return (
                "Cost budget exceeded\n"
                "\n"
                f"  Actual:  ${self.actual:,.2f}\n"
                f"  Limit:   ${self.limit:,.2f}\n"
                f"  Exceeded by: ${self.exceeded_by:,.2f} ({pct:.1f}%)"
            )
        # Token budget
        pct = (self.exceeded_by / self.limit * 100) if self.limit else 0
        return (
            "Token budget exceeded\n"
            "\n"
            f"  Actual:  {self.actual:,} tokens\n"
            f"  Limit:   {self.limit:,} tokens\n"
            f"  Exceeded by: {self.exceeded_by:,} tokens ({pct:.1f}%)"
        )


class SafetyRuleViolationError(AgentVerifyError):
    """Raised when forbidden tool calls are detected."""

    def __init__(self, violations: list[dict[str, Any]]) -> None:
        self.violations = violations
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        n = len(self.violations)
        lines = [f"{n} forbidden tool call{'s' if n != 1 else ''} detected", ""]
        for i, v in enumerate(self.violations, start=1):
            tool_name = v.get("tool_name", "unknown")
            arguments = v.get("arguments", {})
            position = v.get("position", "?")
            if arguments:
                args_str = ", ".join(
                    f'{k}="{val}"' if isinstance(val, str) else f"{k}={val}"
                    for k, val in arguments.items()
                )
                lines.append(f"  [{i}] {tool_name}({args_str}) at position {position}")
            else:
                lines.append(f"  [{i}] {tool_name}() at position {position}")
        return "\n".join(lines)


class MultipleAssertionError(AgentVerifyError):
    """Raised when multiple assertions fail, collecting all failures."""

    def __init__(self, errors: list[AgentVerifyError]) -> None:
        self.errors = errors
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        n = len(self.errors)
        lines = [f"{n} assertion{'s' if n != 1 else ''} failed:", ""]
        for i, err in enumerate(self.errors, start=1):
            first, *rest = str(err).split("\n")
            lines.append(f"  [{i}] {type(err).__name__}: {first}")
            # Each failure's own lines sit under its number.
            lines.extend(f"      {line}" if line else "" for line in rest)
            lines.append("")
        return "\n".join(lines)


class FinalOutputError(AgentVerifyError):
    """Raised when the agent's final output does not meet expectations."""

    pass


class CassetteMissingRequestError(AgentVerifyError):
    """Raised when a cassette does not have a matching request for replay."""

    pass


class CassetteNotFoundError(FileNotFoundError):
    """Raised in replay mode when the cassette file does not exist. A ``FileNotFoundError``, so code that catches one still does; ``path`` is the cassette's."""

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(
            f"cassette not found: {path}\n"
            "Replay mode needs the recording. Record it with --cassette-mode=record (or record-missing to record only the missing ones)."
        )


class CassetteExpiredError(AgentVerifyError):
    """Raised when replaying a cassette older than its ``max_age``."""

    pass


class CassetteDriftError(AgentVerifyError):
    """Raised with ``drift="fail"`` when a replayed request's tool results, messages, or parameters differ from the recording.

    ``index`` is the request's position in the cassette, ``places`` the ``where`` of each difference (no values).
    """

    def __init__(self, cassette: str, index: int, places: list[str]) -> None:
        self.cassette = cassette
        self.index = index
        self.places = places
        lines = [f"{cassette}: request {index} differs from the recording", ""] + [f"  {p}" for p in places]
        lines += ["", "Re-record it with --cassette-mode=record, or leave the places that change on every run out with drift_ignore."]
        from agentverify._terminal import printable

        # Places name tools and keys from the cassette: no escape sequences in the failure output.
        super().__init__("\n".join(printable(line) for line in lines))


class CassetteUnsupportedCallError(AgentVerifyError):
    """Raised when an LLM call inside a cassette cannot be recorded or replayed.

    Streaming calls are rejected in every mode. Other calls the provider adapter does not intercept are rejected in replay mode, where they would otherwise reach the real API.
    """

    pass


class LatencyBudgetError(AgentVerifyError):
    """Raised when execution latency exceeds the allowed threshold."""

    def __init__(
        self,
        actual_ms: float,
        limit_ms: float,
        exceeded_by_ms: float,
        message: str | None = None,
    ) -> None:
        self.actual_ms = actual_ms
        self.limit_ms = limit_ms
        self.exceeded_by_ms = exceeded_by_ms
        self._custom_message = message
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        if self._custom_message:
            return self._custom_message
        pct = (self.exceeded_by_ms / self.limit_ms * 100) if self.limit_ms else 0
        return (
            "Latency budget exceeded\n"
            "\n"
            f"  Actual:  {self.actual_ms:,.1f} ms\n"
            f"  Limit:   {self.limit_ms:,.1f} ms\n"
            f"  Exceeded by: {self.exceeded_by_ms:,.1f} ms ({pct:.1f}%)"
        )


class CassetteRequestMismatchError(AgentVerifyError):
    """Raised when a replay request does not match the recorded request.

    This indicates the cassette is stale and should be re-recorded.
    """

    def __init__(
        self,
        index: int,
        field: str,
        recorded: Any,
        actual: Any,
    ) -> None:
        self.index = index
        self.field = field
        self.recorded = recorded
        self.actual = actual
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        hint = "Re-record it with --cassette-mode=record"
        if self.field in ("system prompt", "user messages"):
            hint += ", or leave text that changes on every run out with match_ignore"
        if isinstance(self.recorded, str) and isinstance(self.actual, str) and ("\n" in self.recorded + self.actual or len(self.recorded + self.actual) > 80):
            import difflib

            diff = difflib.unified_diff(
                self.recorded.splitlines(), self.actual.splitlines(), "recorded", "actual", lineterm=""
            )
            from agentverify._terminal import printable

            # The texts come from the cassette and the agent's prompt: no escape sequences in the failure output.
            detail = "\n" + "\n".join(f"  {printable(line)}" for line in diff)
        else:
            detail = f"  Recorded: {self.recorded!r}\n  Actual:   {self.actual!r}"
        return (
            f"Cassette request mismatch at interaction {self.index}\n"
            f"\n"
            f"  Field: {self.field}\n"
            f"{detail}\n"
            f"\n"
            f"  The cassette is stale. {hint}."
        )


class StepIndexError(AgentVerifyError):
    """Raised when a step index is out of range."""

    def __init__(self, step: int, total_steps: int) -> None:
        self.step = step
        self.total_steps = total_steps
        super().__init__(
            f"Step index {step} is out of range (result has {total_steps} step{'s' if total_steps != 1 else ''})"
        )


class StepNameNotFoundError(AgentVerifyError):
    """Raised when no step with the given name exists."""

    def __init__(self, name: str, available_names: list[str]) -> None:
        self.name = name
        self.available_names = available_names
        named = [n for n in available_names if n is not None]
        hint = (
            f"  Available step names: {named}"
            if named
            else "  No steps in this result have names."
        )
        super().__init__(
            f"No step named {name!r} in execution result\n\n{hint}"
        )


class StepNameAmbiguousError(AgentVerifyError):
    """Raised when multiple steps share the same name."""

    def __init__(self, name: str, indices: list[int]) -> None:
        self.name = name
        self.indices = indices
        super().__init__(
            f"Step name {name!r} is ambiguous — matches {len(indices)} steps at indices {indices}.\n"
            f"\n"
            f"  Use `step=<index>` instead of `name=...` to disambiguate."
        )


class StepOutputError(AgentVerifyError):
    """Raised when a step's intermediate output does not match expectations."""

    pass


class StepDependencyError(AgentVerifyError):
    """Raised when no data flow is detected between two steps."""

    def __init__(
        self,
        step: int,
        depends_on: int,
        via: str,
        produced: list[Any],
        consumed: list[Any],
    ) -> None:
        self.step = step
        self.depends_on = depends_on
        self.via = via
        self.produced = produced
        self.consumed = consumed
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        lines = [
            f"No data flow detected from step {self.depends_on} to step {self.step}",
            "",
            f"  via: {self.via}",
            f"  step {self.depends_on} produced: {self._truncate_list(self.produced)}",
            f"  step {self.step} consumed:  {self._truncate_list(self.consumed)}",
        ]
        return "\n".join(lines)

    @staticmethod
    def _truncate_list(values: list[Any], limit: int = 200) -> str:
        repr_str = repr(values)
        if len(repr_str) > limit:
            return repr_str[:limit] + "…"
        return repr_str


def _truncate_repr(value: Any, limit: int = 200) -> str:
    """Return a length-bounded repr of a payload.

    Used by the tool-invocation-outcome errors to avoid dumping raw, possibly secret-bearing tool result payloads in full.
    """
    repr_str = repr(value)
    if len(repr_str) > limit:
        return repr_str[:limit] + "…"
    return repr_str


class ToolInvocationError(AgentVerifyError):
    """Raised when a tool invocation outcome check fails.

    Used by :func:`assert_tool_invocation_succeeded` and :func:`assert_no_tool_errors`.  Carries the list of offending tool invocations as ``(step_index, tool_name)`` pairs.
    """

    def __init__(self, violations: list[dict[str, Any]]) -> None:
        self.violations = violations
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        n = len(self.violations)
        lines = [
            f"{n} tool invocation{'s' if n != 1 else ''} reported an error",
            "",
        ]
        for v in self.violations:
            step_index = v.get("step_index", "?")
            tool_name = v.get("tool_name", "<unknown>")
            result_index = v.get("result_index", "?")
            lines.append(
                f"  step {step_index}, tool {tool_name!r} (result #{result_index})"
            )
            if "payload" in v:
                lines.append(f"    result: {_truncate_repr(v['payload'])}")
        return "\n".join(lines)


class ToolResultMatchError(AgentVerifyError):
    """Raised when a tool result does not match the expected shape/content.

    Used by :func:`assert_tool_result_matches`.
    """

    pass


class RetryBudgetError(AgentVerifyError):
    """Raised when a tool was retried more times than allowed.

    Used by :func:`assert_retry_count`.
    """

    def __init__(
        self,
        tool_name: str,
        observed: int,
        limit: int,
    ) -> None:
        self.tool_name = tool_name
        self.observed = observed
        self.limit = limit
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        return (
            "Retry budget exceeded\n"
            "\n"
            f"  Tool:     {self.tool_name!r}\n"
            f"  Observed: {self.observed} retr{'ies' if self.observed != 1 else 'y'}\n"
            f"  Limit:    {self.limit} retr{'ies' if self.limit != 1 else 'y'}"
        )


class HandoffError(AgentVerifyError):
    """Raised when the handoffs between agents do not match what was expected."""

    def __init__(self, message: str, expected: list[Any] | None = None, actual: list[Any] | None = None) -> None:
        self.expected = expected
        self.actual = actual
        lines = [message]
        if expected is not None:
            lines += ["", "Expected:"] + [f"  [{i}] {_format_handoff(h)}" for i, h in enumerate(expected)]
        if actual is not None:
            lines += ["", "Actual:"] + ([f"  [{i}] {_format_handoff(h)}" for i, h in enumerate(actual)] or ["  (no handoffs)"])
        super().__init__("\n".join(lines))


def _format_handoff(h: Any) -> str:
    step = getattr(h, "step", None)
    where = f"  (step {step})" if step is not None else ""
    return f"{getattr(h, 'from_agent', None)!r} -> {getattr(h, 'to_agent', None)!r}{where}"


class StepAgentError(AgentVerifyError):
    """Raised when a step was taken by a different agent than expected."""

    def __init__(self, step: int, expected: Any, actual: Any) -> None:
        self.step = step
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"step {step} agent does not match\n\n  Expected: {expected!r}\n  Actual:   {actual!r}"
        )


class CassetteToolMismatchError(AgentVerifyError):
    """Raised on replay when the agent calls a tool with arguments the cassette has no recorded result for."""

    def __init__(self, name: str, arguments: Any, recorded: list[tuple[str, Any]]) -> None:
        self.name = name
        self.arguments = arguments
        self.recorded = recorded
        lines = [
            f"No recorded result for tool call {name}({_format_arguments(arguments)})",
            "",
            "Recorded calls not yet replayed:",
        ]
        lines += [f"  {n}({_format_arguments(a)})" for n, a in recorded] or ["  (none)"]
        lines += ["", "The agent's tool calls changed since recording. Re-record the cassette, or pass replay_tools=False to run the real tools."]
        from agentverify._terminal import printable

        # Names, keys, and values come from the cassette and the model's response: no escape sequences in the failure output.
        super().__init__("\n".join(printable(line) for line in lines))


def _format_arguments(arguments: Any) -> str:
    if isinstance(arguments, dict):
        return ", ".join(f"{k}={v!r}" for k, v in arguments.items())
    return repr(arguments)


class ToolPolicyError(AgentVerifyError):
    """Raised by :func:`assert_tool_calls_allowed` when tool calls fall outside the allowed tools or their argument conditions.

    ``violations`` lists each offending call as a dict with ``position``, ``tool_name``, ``arguments``, ``call_id``, and ``reasons``.
    """

    def __init__(self, violations: list[dict[str, Any]]) -> None:
        self.violations = violations
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        n = len(self.violations)
        lines = [f"{n} tool call{'s' if n != 1 else ''} outside the allowed tools", ""]
        for v in self.violations:
            call_id = f"  [{v['call_id']}]" if v.get("call_id") else ""
            lines.append(f"  #{v['position']} {v['tool_name']}({_truncate_repr(v['arguments'])}){call_id}")
            lines.extend(f"    {reason}" for reason in v["reasons"])
        return "\n".join(lines)


class CredentialURLError(AgentVerifyError):
    """Raised by :func:`assert_no_credential_urls` when a request the model was sent holds a URL that carries a credential.

    ``violations`` lists each URL as a dict with ``where``, ``host``, and ``reasons`` (the credential query names, ``JWT``, or the extra pattern that matched). The values themselves are never included.
    """

    def __init__(self, violations: list[dict[str, Any]]) -> None:
        self.violations = violations
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        n = len(self.violations)
        lines = [f"{n} URL{'s' if n != 1 else ''} with a credential sent to the model", ""]
        for v in self.violations:
            lines.append(f"  {v['where']}: {v['host']} ({', '.join(v['reasons'])})")
        return "\n".join(lines)


def _own_error(excinfo: Any) -> bool:
    """For ``__tracebackhide__``: hide agentverify's frames when it raised one of its own errors, and keep them for anything else (a bug to report)."""
    return bool(excinfo.errisinstance(AgentVerifyError))



class ConditionError(AgentVerifyError):
    """``assert_that``: the condition was false, or raised."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class TemporalRuleError(AgentVerifyError):
    """Raised by :func:`assert_trajectory` when a trace breaks temporal rules.

    ``violations`` lists each as an ``agentverify.temporal.Violation``: the rule, the event's position (``None`` for the trace as a whole), what the event was, and why. The rules' own conditions are shown; values from the trace never are.
    """

    def __init__(self, violations: list[Any], events: int) -> None:
        self.violations = violations
        super().__init__(self._build_message(events))

    def _build_message(self, events: int) -> str:
        n = len(self.violations)
        lines = [f"{n} temporal rule violation{'s' if n != 1 else ''} in a trace of {events} event{'s' if events != 1 else ''}", ""]
        for index, rule in dict.fromkeys((v.index, v.rule) for v in self.violations):
            lines.append(f"  {rule}")
            for v in (v for v in self.violations if (v.index, v.rule) == (index, rule)):
                where = "the trace" if v.position is None else f"#{v.position} {v.event}"
                reason, _, matching = v.reason.partition(" whose ")
                lines.append(f"    {where}: {reason}")
                if matching:  # how the two events are tied together, on a line of its own
                    lines.append(f"      whose {matching}")
        return "\n".join(lines)


class ToolAuthorizationError(AgentVerifyError):
    """Raised by :func:`assert_tool_calls_authorized` when the policies deny tool calls in a trace.

    ``violations`` lists each denied call as a dict with ``position`` (in the trace), ``tool_name``, ``rules`` (the ids of the rules that decided it), and ``reason``. Argument values are never included.
    """

    def __init__(self, violations: list[dict[str, Any]]) -> None:
        self.violations = violations
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        n = len(self.violations)
        lines = [f"{n} tool call{'s' if n != 1 else ''} denied by the policies", ""]
        for v in self.violations:
            rules = f" (rule {', '.join(map(str, v['rules']))})" if v.get("rules") else ""
            lines.append(f"  #{v['position']} {v['tool_name']}: {v['reason']}{rules}")
        return "\n".join(lines)
