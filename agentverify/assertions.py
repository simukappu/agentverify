"""Assertion engine for agentverify.

Provides assertion functions for verifying tool call sequences, cost/token budgets, safety guardrails, and batch assertion execution.

Each assertion sets ``__tracebackhide__``, so pytest shows a failure at the test's own line rather than inside agentverify.
"""

from __future__ import annotations

import decimal
import json
import math
import numbers
import re
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

from agentverify._checks import checked
from agentverify._deprecation import deprecated as _deprecated
from agentverify.errors import (
    AgentVerifyError,
    CostBudgetError,
    FinalOutputError,
    HandoffError,
    LatencyBudgetError,
    MultipleAssertionError,
    RetryBudgetError,
    SafetyRuleViolationError,
    ToolCallSequenceError,
    ToolInvocationError,
    ToolResultMatchError,
)
from agentverify.matchers import OrderMode
from agentverify.models import ExecutionResult, Handoff, ToolCall, _same_agent
from agentverify import _json as safe_json

if TYPE_CHECKING:
    from agentverify.temporal import Rule, RuleCoverage, Violation


def _tool_call_matches(
    expected: ToolCall,
    actual: ToolCall,
    partial_args: bool,
) -> bool:
    """Check whether two ToolCalls match.

    Names must match exactly.  Argument matching depends on *partial_args*:
    - False: arguments must be equal (ANY matcher still works via __eq__)
    - True:  only keys present in expected.arguments are checked
    """
    if expected.name != actual.name:
        return False

    if partial_args:
        for key, value in expected.arguments.items():
            if key not in actual.arguments:
                return False
            if value != actual.arguments[key]:
                return False
        return True

    return expected.arguments == actual.arguments


@checked
def assert_tool_calls(
    result: ExecutionResult,
    expected: list[ToolCall],
    order: OrderMode = OrderMode.EXACT,
    partial_args: bool = False,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify the tool call sequence in an ExecutionResult.

    Args:
        result: The ExecutionResult to verify.
        expected: Expected ToolCall list.
        order: Comparison mode (EXACT, IN_ORDER, ANY_ORDER).
        partial_args: When True, only keys present in expected arguments are checked against actual arguments.

    Raises:
        ToolCallSequenceError: When a mismatch is detected.
    """
    __tracebackhide__ = True
    actual = result.tool_calls

    if order == OrderMode.EXACT:
        _assert_exact(expected, actual, partial_args)
    elif order == OrderMode.IN_ORDER:
        _assert_in_order(expected, actual, partial_args)
    elif order == OrderMode.ANY_ORDER:
        _assert_any_order(expected, actual, partial_args)
    else:  # pragma: no cover — OrderMode is a closed enum
        pass


def _assert_exact(
    expected: list[ToolCall],
    actual: list[ToolCall],
    partial_args: bool,
) -> None:
    """EXACT mode: same length and same tool calls at each position."""
    __tracebackhide__ = True
    if len(expected) != len(actual):
        # first_mismatch_index is the first position that differs,
        # or min(len(expected), len(actual)) if one list is shorter.
        mismatch = min(len(expected), len(actual))
        for i in range(mismatch):
            if not _tool_call_matches(expected[i], actual[i], partial_args):
                mismatch = i
                break
        raise ToolCallSequenceError(
            expected=expected,
            actual=actual,
            first_mismatch_index=mismatch,
        )

    for i in range(len(expected)):
        if not _tool_call_matches(expected[i], actual[i], partial_args):
            raise ToolCallSequenceError(
                expected=expected,
                actual=actual,
                first_mismatch_index=i,
            )


def _assert_in_order(
    expected: list[ToolCall],
    actual: list[ToolCall],
    partial_args: bool,
) -> None:
    """IN_ORDER mode: expected must be a subsequence of actual.

    Uses a two-pointer approach: walk through actual looking for each expected element in order.
    """
    __tracebackhide__ = True
    if not expected:
        return

    exp_idx = 0
    for act_idx in range(len(actual)):
        if exp_idx < len(expected) and _tool_call_matches(
            expected[exp_idx], actual[act_idx], partial_args
        ):
            exp_idx += 1

    if exp_idx < len(expected):
        # The first unmatched expected element is the mismatch point
        raise ToolCallSequenceError(
            expected=expected,
            actual=actual,
            first_mismatch_index=exp_idx,
        )


def _assert_any_order(
    expected: list[ToolCall],
    actual: list[ToolCall],
    partial_args: bool,
) -> None:
    """ANY_ORDER mode: all expected tool calls must exist in actual."""
    __tracebackhide__ = True
    for i, exp_tc in enumerate(expected):
        found = any(
            _tool_call_matches(exp_tc, act_tc, partial_args)
            for act_tc in actual
        )
        if not found:
            raise ToolCallSequenceError(
                expected=expected,
                actual=actual,
                first_mismatch_index=i,
            )


def _finite_limit(name: str, value: Any) -> None:
    """A limit must be a finite real number (int, float, Decimal, numpy's, ...): a comparison with ``nan`` is always false, so a ``nan`` limit would never fail."""
    if value is None:
        return
    try:
        finite = not isinstance(value, bool) and isinstance(value, numbers.Real | decimal.Decimal) and math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite number, got {value!r}")


def _plain(value: Any) -> Any:
    """A validated limit as an int or a float, so the comparisons and the error message work for Decimal, Fraction, and numpy's numbers too."""
    if value is None or isinstance(value, (int, float)) and not isinstance(value, bool) and type(value) in (int, float):
        return value
    number = float(value)
    return int(number) if number.is_integer() else number


def _measured(value: Any) -> float:
    """A measured cost or time as a float, whatever number type it came as (Decimal's NaN becomes float nan)."""
    return float(value)


def _unmeasurable(value: float) -> bool:
    return isinstance(value, float) and math.isnan(value)


@checked
def assert_cost(
    result: ExecutionResult,
    max_tokens: Optional[int] = None,
    max_cost_usd: Optional[float] = None,
    strict: bool = False,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify that cost/token consumption is within budget.

    Args:
        result: The ExecutionResult to verify.
        max_tokens: Maximum allowed total tokens.
        max_cost_usd: Maximum allowed cost in USD.
        strict: When True, raise CostBudgetError if token_usage or total_cost_usd is None when the corresponding limit is set. Default False silently passes when data is unavailable. A count is None when it is not known in full: a cassette's or ``from_otel``'s ``token_usage`` is None when a call reported no usage, rather than the sum of the others, so strict mode fails on an incomplete count too.

    Raises:
        CostBudgetError: When budget is exceeded, when the cost is ``nan``, or when strict=True and the required data is missing.
        ValueError: When a limit is not a finite number.
    """
    __tracebackhide__ = True
    _finite_limit("max_tokens", max_tokens)
    _finite_limit("max_cost_usd", max_cost_usd)
    max_tokens, max_cost_usd = _plain(max_tokens), _plain(max_cost_usd)
    if max_tokens is not None:
        if result.token_usage is not None:
            actual_tokens = result.token_usage.total_tokens
            if actual_tokens > max_tokens:
                raise CostBudgetError(
                    actual=actual_tokens,
                    limit=max_tokens,
                    exceeded_by=actual_tokens - max_tokens,
                )
        else:
            # Not known in full: the calls that reported usage are a lower bound, and over the limit already is over it.
            # The larger of the two lower bounds: what the calls reported, and what the steps that have a usage show.
            known = max(getattr(result, "_reported_tokens", None) or 0, sum(s.token_usage.total_tokens for s in result.steps if s.token_usage is not None))
            if known > max_tokens:
                raise CostBudgetError(
                    actual=known,
                    limit=max_tokens,
                    exceeded_by=known - max_tokens,
                    message=f"token_usage is not known in full, and the calls that reported it used at least {known} tokens, over the limit of {max_tokens}",
                )
            if strict:
                raise CostBudgetError(
                    actual=0,
                    limit=max_tokens,
                    exceeded_by=0,
                    message="token_usage is None but strict mode requires it",
                )

    if max_cost_usd is not None:
        if result.total_cost_usd is not None:
            cost = _measured(result.total_cost_usd)  # a plain number, as the limit is, so Decimal and float compare
            if _unmeasurable(cost):
                raise CostBudgetError(
                    actual=cost,
                    limit=max_cost_usd,
                    exceeded_by=0.0,
                    message="total_cost_usd is nan, so it cannot be checked against the limit",
                )
            if cost > max_cost_usd:
                raise CostBudgetError(
                    actual=cost,
                    limit=max_cost_usd,
                    exceeded_by=cost - max_cost_usd,
                )
        elif strict:
            raise CostBudgetError(
                actual=0.0,
                limit=max_cost_usd,
                exceeded_by=0.0,
                message="total_cost_usd is None but strict mode requires it",
            )


@checked
def assert_latency(
    result: ExecutionResult,
    max_ms: float,
    strict: bool = False,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify that execution latency is within the allowed threshold.

    Args:
        result: The ExecutionResult to verify.
        max_ms: Maximum allowed latency in milliseconds.
        strict: When True, raise LatencyBudgetError if duration_ms is None. Default False silently passes when data is unavailable.

    Raises:
        LatencyBudgetError: When latency exceeds the threshold, when it is ``nan``, or when strict=True and duration_ms is None.
        ValueError: When max_ms is not a finite number.
    """
    __tracebackhide__ = True
    _finite_limit("max_ms", max_ms)
    max_ms = _plain(max_ms)
    if result.duration_ms is not None:
        took = _measured(result.duration_ms)
        if _unmeasurable(took):
            raise LatencyBudgetError(
                actual_ms=took,
                limit_ms=max_ms,
                exceeded_by_ms=0.0,
                message="duration_ms is nan, so it cannot be checked against the limit",
            )
        if took > max_ms:
            raise LatencyBudgetError(
                actual_ms=took,
                limit_ms=max_ms,
                exceeded_by_ms=took - max_ms,
            )
    elif strict:
        raise LatencyBudgetError(
            actual_ms=0.0,
            limit_ms=max_ms,
            exceeded_by_ms=0.0,
            message="duration_ms is None but strict mode requires it",
        )


@checked
def assert_tool_calls_allowed(
    result: ExecutionResult,
    allowed: dict[str, Optional[dict]],
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify that every tool call is to an allowed tool, with arguments within its conditions.

    All violations are collected and reported at once.

    Args:
        result: The ExecutionResult to verify.
        allowed: Tool name to the JSON Schema its arguments must meet, or ``None`` to allow the tool with any arguments. The schema is a small part of JSON Schema: ``type``, ``enum``, ``const``, ``minimum``, ``maximum``, ``minLength``, ``maxLength``, ``pattern``, ``required``, ``properties``, and ``additionalProperties``. Another keyword raises ``ValueError``. Unlike JSON Schema, ``integer`` takes no float such as ``3.0``; booleans are never numbers, ``number`` takes no NaN or infinity, and ``enum`` / ``const`` compare types too.

    Raises:
        ToolPolicyError: When a call is to a tool not in *allowed*, or its arguments miss the conditions.
        ValueError: When *allowed* holds a schema keyword this assertion does not check.
    """
    __tracebackhide__ = True
    from agentverify._schema import check_schema, violations as schema_violations
    from agentverify.errors import ToolPolicyError

    if not isinstance(allowed, dict):
        raise ValueError(f"allowed must map tool names to argument schemas (or None), got {allowed!r}")
    for name, schema in allowed.items():
        if schema is not None:
            check_schema(schema, f"allowed[{name!r}]")

    found: list[dict] = []
    for position, tc in enumerate(result.tool_calls):
        if tc.name not in allowed:
            reasons = ["not an allowed tool"]
        elif allowed[tc.name] is None:
            continue
        else:
            reasons = schema_violations(tc.arguments, allowed[tc.name])
        if reasons:
            found.append({"position": position, "tool_name": tc.name, "arguments": tc.arguments, "call_id": tc.call_id, "reasons": reasons})
    if found:
        raise ToolPolicyError(violations=found)


@checked
def assert_no_tool_call(
    result: ExecutionResult,
    forbidden_tools: list[str],
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify that no forbidden tools were called.

    All violations are collected and reported at once.

    Args:
        result: The ExecutionResult to verify.
        forbidden_tools: List of forbidden tool names.

    Raises:
        SafetyRuleViolationError: When forbidden tool calls are detected.
    """
    __tracebackhide__ = True
    forbidden_set = set(forbidden_tools)
    violations: list[dict] = []

    for position, tc in enumerate(result.tool_calls):
        if tc.name in forbidden_set:
            violations.append(
                {
                    "tool_name": tc.name,
                    "arguments": tc.arguments,
                    "position": position,
                }
            )

    if violations:
        raise SafetyRuleViolationError(violations=violations)


def _normalize_contains(
    fn_name: str, contains: str | Iterable[str] | None
) -> tuple[list[str] | None, bool]:
    """Return *contains* as a list of substrings, plus whether it was given as a single string."""
    single = isinstance(contains, str)
    substrings = None if contains is None else [contains] if single else list(contains)
    if substrings == []:
        raise ValueError(f"{fn_name} contains= must not be empty")
    return substrings, single


def _missing_substrings(text: str, substrings: list[str], case_sensitive: bool) -> list[str]:
    """Return the substrings that do not appear in *text*, compared with ``str.casefold()`` when not case-sensitive."""
    fold = (lambda t: t) if case_sensitive else str.casefold
    haystack = fold(text)
    return [sub for sub in substrings if fold(sub) not in haystack]


def _contains_failure(single: bool, case_sensitive: bool, missing: list[str]) -> tuple[str, str]:
    """Return the ``expected substring(s)`` header phrase and the detail line for a failed *contains* check."""
    header = "expected substring" if single else "expected substrings"
    if not case_sensitive:
        header += " (case-insensitive)"
    detail = f"  Substring: {missing[0]!r}" if single else f"  Missing:   {missing!r}"
    return header, detail


@checked
def assert_final_output(
    result: ExecutionResult,
    contains: Optional[str | list[str]] = None,
    equals: Optional[str] = None,
    matches: Optional[str] = None,
    case_sensitive: bool = True,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify the agent's final text output.

    At least one of *contains*, *equals*, or *matches* must be provided.

    Args:
        result: The ExecutionResult to verify.
        contains: Substring that must appear in final_output, or a list of substrings that must all appear.
        equals: Exact string that final_output must equal.
        matches: Regex pattern that final_output must match.
        case_sensitive: When False, *contains* ignores case. *equals* and *matches* are unaffected; use ``(?i)`` in the pattern for a case-insensitive regex.

    Raises:
        FinalOutputError: When the final output does not meet expectations.
    """
    __tracebackhide__ = True
    if contains is None and equals is None and matches is None:
        raise ValueError(
            "assert_final_output requires at least one of: contains, equals, matches"
        )

    substrings, single = _normalize_contains("assert_final_output", contains)

    if result.final_output is None:
        raise FinalOutputError("final_output is None")

    output = result.final_output

    if equals is not None:
        if output != equals:
            raise FinalOutputError(
                f"final_output does not equal expected\n"
                f"\n"
                f"  Expected: {equals!r}\n"
                f"  Actual:   {output!r}"
            )

    if substrings is not None:
        missing = _missing_substrings(output, substrings, case_sensitive)
        if missing:
            header, detail = _contains_failure(single, case_sensitive, missing)
            raise FinalOutputError(
                f"final_output does not contain {header}\n"
                f"\n"
                f"{detail}\n"
                f"  Actual:    {output!r}"
            )

    if matches is not None:
        if not re.search(matches, output):
            raise FinalOutputError(
                f"final_output does not match pattern\n"
                f"\n"
                f"  Pattern: {matches!r}\n"
                f"  Actual:  {output!r}"
            )


def assert_all(
    result: ExecutionResult,
    *assertions: Callable[[ExecutionResult], None],
) -> None:
    """Execute multiple assertions, collecting all failures.

    Each assertion is a callable that takes an ExecutionResult and returns None or raises an AgentVerifyError.  All assertions are executed even if some fail.

    Args:
        result: The ExecutionResult to verify.
        *assertions: Callable assertions to execute.

    Raises:
        MultipleAssertionError: When one or more assertions fail.
    """
    __tracebackhide__ = True
    errors: list[AgentVerifyError] = []

    for assertion in assertions:
        try:
            assertion(result)
        except AgentVerifyError as exc:
            errors.append(exc)

    if errors:
        raise MultipleAssertionError(errors=errors)



# ---------------------------------------------------------------------------
# Step-level assertions
# ---------------------------------------------------------------------------


def _resolve_step(
    result: ExecutionResult,
    step: int | None,
    name: str | None,
):
    """Resolve a step specifier into a Step object.

    Exactly one of ``step`` or ``name`` must be provided.
    """
    from agentverify.errors import (
        StepIndexError,
        StepNameAmbiguousError,
        StepNameNotFoundError,
    )

    if (step is None) == (name is None):
        raise ValueError(
            "Exactly one of `step` or `name` must be provided"
        )

    if step is not None:
        if step < 0 or step >= len(result.steps):
            raise StepIndexError(step=step, total_steps=len(result.steps))
        return result.steps[step]

    # name-based lookup
    matches = [s for s in result.steps if s.name == name]
    if not matches:
        raise StepNameNotFoundError(
            name=name,
            available_names=[s.name for s in result.steps],
        )
    if len(matches) > 1:
        raise StepNameAmbiguousError(
            name=name,
            indices=[s.index for s in matches],
        )
    return matches[0]


@checked
def assert_step(
    result: ExecutionResult,
    step: int | None = None,
    name: str | None = None,
    expected_tool: Optional["ToolCall"] = None,
    expected_tools: Optional[list["ToolCall"]] = None,
    order: OrderMode = OrderMode.EXACT,
    partial_args: bool = False,
    agent: Any = None,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify the tool call(s) at a specific step, and optionally which agent acted there.

    Exactly one of ``step`` (0-indexed) or ``name`` (from :func:`step_probe`) must be provided.  Exactly one of ``expected_tool`` or ``expected_tools`` must be provided, unless only ``agent`` is checked.  Use ``expected_tools=[]`` to assert the step made no tool calls.  ``agent`` is compared with ``Step.agent`` and accepts ``ANY`` and ``MATCHES``.

    Raises:
        StepIndexError: step index out of range.
        StepNameNotFoundError: no step with the given name.
        StepNameAmbiguousError: multiple steps share the name.
        ToolCallSequenceError: the step's tool calls don't match.
        StepAgentError: the step's agent doesn't match.
    """
    __tracebackhide__ = True
    if agent is not None and expected_tool is None and expected_tools is None:
        resolved_step = _resolve_step(result, step, name)
        _assert_step_agent(resolved_step, agent)
        return
    if (expected_tool is None) == (expected_tools is None):
        raise ValueError(
            "Exactly one of `expected_tool` or `expected_tools` must be provided"
        )

    resolved_step = _resolve_step(result, step, name)
    if agent is not None:
        _assert_step_agent(resolved_step, agent)
    expected_list: list[ToolCall]
    if expected_tool is not None:
        expected_list = [expected_tool]
    else:
        expected_list = list(expected_tools or [])

    actual = resolved_step.tool_calls

    if order == OrderMode.EXACT:
        _assert_step_exact(resolved_step, expected_list, actual, partial_args)
    elif order == OrderMode.IN_ORDER:
        _assert_step_in_order(resolved_step, expected_list, actual, partial_args)
    else:  # OrderMode.ANY_ORDER — OrderMode is a closed enum
        _assert_step_any_order(resolved_step, expected_list, actual, partial_args)


def _assert_step_agent(step_obj: Any, agent: Any) -> None:
    __tracebackhide__ = True
    from agentverify.errors import StepAgentError

    if not _agent_matches(agent, step_obj.agent):
        raise StepAgentError(step=step_obj.index, expected=agent, actual=step_obj.agent)


def _assert_step_exact(step_obj, expected, actual, partial_args) -> None:
    __tracebackhide__ = True
    if len(expected) != len(actual):
        mismatch = min(len(expected), len(actual))
        for i in range(mismatch):
            if not _tool_call_matches(expected[i], actual[i], partial_args):
                mismatch = i
                break
        raise ToolCallSequenceError(
            expected=expected,
            actual=actual,
            first_mismatch_index=mismatch,
            step_index=step_obj.index,
            step_name=step_obj.name,
        )
    for i in range(len(expected)):
        if not _tool_call_matches(expected[i], actual[i], partial_args):
            raise ToolCallSequenceError(
                expected=expected,
                actual=actual,
                first_mismatch_index=i,
                step_index=step_obj.index,
                step_name=step_obj.name,
            )


def _assert_step_in_order(step_obj, expected, actual, partial_args) -> None:
    __tracebackhide__ = True
    if not expected:
        return
    exp_idx = 0
    for act in actual:
        if exp_idx < len(expected) and _tool_call_matches(
            expected[exp_idx], act, partial_args
        ):
            exp_idx += 1
    if exp_idx < len(expected):
        raise ToolCallSequenceError(
            expected=expected,
            actual=actual,
            first_mismatch_index=exp_idx,
            step_index=step_obj.index,
            step_name=step_obj.name,
        )


def _assert_step_any_order(step_obj, expected, actual, partial_args) -> None:
    __tracebackhide__ = True
    for i, exp_tc in enumerate(expected):
        if not any(_tool_call_matches(exp_tc, a, partial_args) for a in actual):
            raise ToolCallSequenceError(
                expected=expected,
                actual=actual,
                first_mismatch_index=i,
                step_index=step_obj.index,
                step_name=step_obj.name,
            )


@checked
def assert_step_output(
    result: ExecutionResult,
    step: int | None = None,
    name: str | None = None,
    contains: str | list[str] | None = None,
    equals: str | None = None,
    matches: str | None = None,
    case_sensitive: bool = True,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify the intermediate text output of a specific step.

    Exactly one of ``step`` or ``name`` must be provided.  At least one of ``contains``, ``equals``, or ``matches`` must be provided.  ``contains`` and ``case_sensitive`` behave as in :func:`assert_final_output`.
    """
    __tracebackhide__ = True
    from agentverify.errors import StepOutputError

    if contains is None and equals is None and matches is None:
        raise ValueError(
            "assert_step_output requires at least one of: contains, equals, matches"
        )
    substrings, single = _normalize_contains("assert_step_output", contains)

    resolved_step = _resolve_step(result, step, name)
    output = resolved_step.output

    step_label = f"step {resolved_step.index}"
    if resolved_step.name:
        step_label += f" ({resolved_step.name!r})"

    if output is None:
        raise StepOutputError(f"{step_label} has no output")

    if equals is not None and output != equals:
        raise StepOutputError(
            f"{step_label} output does not equal expected\n"
            f"\n"
            f"  Expected: {equals!r}\n"
            f"  Actual:   {output!r}"
        )
    if substrings is not None:
        missing = _missing_substrings(output, substrings, case_sensitive)
        if missing:
            header, detail = _contains_failure(single, case_sensitive, missing)
            raise StepOutputError(
                f"{step_label} output does not contain {header}\n"
                f"\n"
                f"{detail}\n"
                f"  Actual:    {output!r}"
            )
    if matches is not None:
        if not re.search(matches, output):
            raise StepOutputError(
                f"{step_label} output does not match pattern\n"
                f"\n"
                f"  Pattern: {matches!r}\n"
                f"  Actual:  {output!r}"
            )


@checked
def assert_step_uses_result_from(
    result: ExecutionResult,
    step: int | str,
    depends_on: int | str,
    via: str = "any",
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify that step N's input references data produced by step M.

    Checks that any produced value from step M appears as a consumed value in step N.

    * Produced values: step M's ``tool_results``,
      ``tool_calls[*].result``, ``output``.
    * Consumed values: step N's ``input_context``,
      ``tool_calls[*].arguments``.

    Matching is substring for strings, structural equality for containers.

    Args:
        step: Step that should consume data.  Accepts int (index) or str (name).
        depends_on: Step that should produce data.  Same specifier rules.
        via: One of ``"tool_result"``, ``"output"``, or ``"any"``. Restricts which channel of produced values is checked.
    """
    __tracebackhide__ = True
    from agentverify.errors import StepDependencyError

    if via not in ("tool_result", "output", "any"):
        raise ValueError(
            f"via must be one of 'tool_result', 'output', 'any' — got {via!r}"
        )

    consumer = _resolve_step_by_spec(result, step)
    producer = _resolve_step_by_spec(result, depends_on)

    produced = _produced_values(producer, via)
    consumed = _consumed_values(consumer)

    for p in produced:
        # A produced value flows when it equals a consumed value, or
        # any of its leaves appears inside a consumed value.
        # Strings are also passed through _leaves so that JSON-encoded
        # tool results can be descended and their primitives extracted.
        candidates: list = []
        if isinstance(p, (int, float, bool)) or p is None:
            candidates.append(p)
        else:
            candidates.extend(_leaves(p))
            if p not in candidates:
                candidates.append(p)  # direct equality fallback
        for cand in candidates:
            for c in consumed:
                if _value_matches(cand, c):
                    return

    raise StepDependencyError(
        step=consumer.index,
        depends_on=producer.index,
        via=via,
        produced=produced,
        consumed=consumed,
    )


def _resolve_step_by_spec(result: ExecutionResult, spec: int | str):
    """Resolve a step spec (int index or str name) into a Step."""
    if isinstance(spec, int):
        return _resolve_step(result, step=spec, name=None)
    if isinstance(spec, str):
        return _resolve_step(result, step=None, name=spec)
    raise TypeError(
        f"step spec must be int or str, got {type(spec).__name__}"
    )


def _produced_values(step_obj, via: str) -> list:
    """Collect values produced by a step that downstream steps might use."""
    produced: list = []
    if via in ("tool_result", "any"):
        produced.extend(step_obj.tool_results)
        for tc in step_obj.tool_calls:
            if tc.result is not None:
                produced.append(tc.result)
    if via in ("output", "any"):
        if step_obj.output is not None:
            produced.append(step_obj.output)
    return produced


def _consumed_values(step_obj) -> list:
    """Collect values that a step consumed as input."""
    consumed: list = []
    if step_obj.input_context is not None:
        consumed.append(step_obj.input_context)
    for tc in step_obj.tool_calls:
        consumed.append(tc.arguments)
    return consumed


def _value_matches(produced, consumed) -> bool:
    """Return True when ``produced`` appears inside ``consumed``.

    - Direct equality always matches.
    - String produced in string consumed → substring match.
    - String produced in a container consumed → recurse into each leaf
      string of the container and substring-search there.  Recursing rather than serialising the whole container avoids false negatives introduced by JSON escaping (``\\n``, ``\\"``, etc).
    - Numeric / boolean produced in any non-string consumed →
      substring search on the container's JSON serialisation; this catches values embedded in nested structures without the escape hazard that strings face.
    - Non-primitive produced values are only matched via direct equality
      (callers are expected to pass leaves via :func:`_leaves`).
    """
    if produced == consumed:
        return True

    if isinstance(produced, str):
        if not produced:
            return False
        # For numeric-literal strings, use boundary-aware matching so
        # e.g. ``"231"`` does not falsely appear inside ``1231``.
        numeric_variants = _numeric_string_variants(produced)
        if numeric_variants:
            if isinstance(consumed, str):
                for needle in numeric_variants:
                    if _contains_number(consumed, needle):
                        return True
                return False
            # Walk leaves to avoid JSON escaping artefacts.
            for leaf in _leaves(consumed):
                if isinstance(leaf, str):
                    for needle in numeric_variants:
                        if _contains_number(leaf, needle):
                            return True
                elif isinstance(leaf, (int, float, bool)):
                    # e.g. produced="231317" vs consumed leaf int 231317.
                    for needle in numeric_variants:
                        if str(leaf) == needle:
                            return True
            return False

        if isinstance(consumed, str):
            return produced in consumed
        # Walk leaf strings inside the container so escape artefacts
        # from JSON serialisation don't break substring matches.
        for leaf in _leaves(consumed):
            if isinstance(leaf, str) and produced in leaf:
                return True
        return False

    # Non-string primitives: walk leaves in the consumed container and
    # compare against each leaf for structural (or numeric) equality.
    if isinstance(produced, (int, float, bool)) and not isinstance(consumed, str):
        for leaf in _leaves(consumed):
            if leaf == produced:
                return True
            if isinstance(leaf, str):
                # Produced int 42 may appear as the string "42" inside
                # a tool call argument; compare via the stringified form.
                if str(produced) in leaf:
                    return True
        return False

    return False


_NUMERIC_PATTERN = re.compile(r"^-?\d+(?:\.\d+)?$")


def _numeric_string_variants(value: str) -> list[str]:
    """Return alternative string representations for a numeric literal.

    E.g. ``"231317.0"`` → ``["231317.0", "231317"]`` so substring searches match both ``"a": 231317`` (int-encoded) and ``"a": 231317.0`` (float-encoded) downstream forms.
    """
    stripped = value.strip()
    if not _NUMERIC_PATTERN.match(stripped):
        return []
    variants: list[str] = [stripped]
    # Once the regex matches, ``float`` parsing is guaranteed to succeed.
    as_float = float(stripped)
    if as_float.is_integer():
        as_int = int(as_float)
        if str(as_int) != stripped:
            variants.append(str(as_int))
    return variants


def _contains_number(target: str, needle: str) -> bool:
    """Substring search with word boundaries on digit/sign boundaries.

    Avoids false positives like ``"231"`` matching inside ``"1231"``.
    """
    if not needle:
        return False
    pattern = rf"(?<![\d.]){re.escape(needle)}(?![\d])"
    return re.search(pattern, target) is not None


def _leaves(value, _seen: set[int] | None = None):
    """Yield leaf (non-container) values from a nested structure.

    Strings that successfully parse as JSON are recursively descended — this lets us extract primitive values embedded in JSON-serialized tool results (common in cassette-based tests).

    A ``_seen`` set of ``id(container)`` values guards against circular references in the input structure so we don't recurse forever.
    """
    if _seen is None:
        _seen = set()

    if isinstance(value, (dict, list, tuple, set, frozenset)):
        if id(value) in _seen:
            return
        _seen.add(id(value))

    if isinstance(value, dict):
        for v in value.values():
            yield from _leaves(v, _seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            yield from _leaves(v, _seen)
    elif isinstance(value, str):
        # Try to see if the string is JSON; if so, descend into it.
        stripped = value.strip()
        if stripped and stripped[0] in "[{":
            try:
                parsed = safe_json.loads(stripped)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                yield value  # keep the raw string itself as a candidate too
                yield from _leaves(parsed, _seen)
                return
        yield value
    else:
        yield value


# ---------------------------------------------------------------------------
# Tool result assertions (tool invocation outcome)
# ---------------------------------------------------------------------------


def _tool_name_at(step_obj, result_index: int) -> str:
    """Best-effort tool name for the result at ``result_index`` in a step.

    Tool calls and tool results are not always 1:1, so this maps by position when possible and falls back to a generic label.
    """
    calls = step_obj.tool_calls
    if 0 <= result_index < len(calls):
        return calls[result_index].name
    if len(calls) == 1:
        return calls[0].name
    return "<unknown>"


@checked
def assert_tool_invocation_succeeded(
    result: ExecutionResult,
    step: int | None = None,
    name: str | None = None,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify that the tool call(s) at a step produced a usable result.

    Exactly one of ``step`` (0-indexed) or ``name`` (from :func:`step_probe`) must be provided.

    Fails only when a tool result at the step is a **known error** (the adapter or classifier flagged it).  Results whose outcome is unknown, or steps with no observed tool results (e.g. a terminal tool call on cassette replay), pass.  To require that a result is actually present and well-shaped, use :func:`assert_tool_result_matches`.

    Raises:
        ToolInvocationError: When any tool result at the step is a known error.
    """
    __tracebackhide__ = True
    resolved = _resolve_step(result, step, name)
    violations: list[dict] = []
    for i in range(len(resolved.tool_results)):
        if resolved.tool_result_is_error(i) is True:
            violations.append(
                {
                    "step_index": resolved.index,
                    "tool_name": _tool_name_at(resolved, i),
                    "result_index": i,
                    "payload": resolved.tool_results[i],
                }
            )
    if violations:
        raise ToolInvocationError(violations=violations)


@checked
def assert_no_tool_errors(result: ExecutionResult, *, tag: Optional[str] = None) -> None:
    """Verify that no tool invocation in the whole run produced an error.

    Walks every step and fails if any tool result anywhere is a **known error**.  Lenient on unknown / absent outcomes, exactly like :func:`assert_tool_invocation_succeeded`, so the two stay consistent.

    Use this as a blanket safety net when every tool is expected to succeed.  For agents whose correct behaviour includes a recover-from-failure step (a retry, a fallback to another tool), do not use this gate; assert success on the specific steps that must succeed with :func:`assert_tool_invocation_succeeded` instead.

    Raises:
        ToolInvocationError: When any tool result in the run is a known error.
    """
    __tracebackhide__ = True
    violations: list[dict] = []
    for resolved in result.steps:
        for i in range(len(resolved.tool_results)):
            if resolved.tool_result_is_error(i) is True:
                violations.append(
                    {
                        "step_index": resolved.index,
                        "tool_name": _tool_name_at(resolved, i),
                        "result_index": i,
                        "payload": resolved.tool_results[i],
                    }
                )
    if violations:
        raise ToolInvocationError(violations=violations)


def _stringify_tool_result(value) -> str:
    """Render a tool result as a string for content matching."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):  # pragma: no cover — default=str is total
        return str(value)


@checked
def assert_tool_result_matches(
    result: ExecutionResult,
    step: int | None = None,
    name: str | None = None,
    contains: str | list[str] | None = None,
    matches: str | None = None,
    case_sensitive: bool = True,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify that a tool result at a step matches expected content.

    Exactly one of ``step`` or ``name`` must be provided.  Exactly one of ``contains`` (substring, or a list of substrings) or ``matches`` (regex, ``re.search`` semantics) must be provided.  ``case_sensitive=False`` ignores case in ``contains`` only.

    Each tool result at the step is stringified (strings pass through; other values are JSON-encoded).  The assertion passes if **any** tool result matches; with a list, every substring must appear in that same result.

    Raises:
        ToolResultMatchError: When no tool result matches, or the step has no tool results to match against.
    """
    __tracebackhide__ = True
    if (contains is None) == (matches is None):
        raise ValueError(
            "assert_tool_result_matches requires exactly one of: contains, matches"
        )
    substrings, single = _normalize_contains("assert_tool_result_matches", contains)

    resolved = _resolve_step(result, step, name)

    step_label = f"step {resolved.index}"
    if resolved.name:
        step_label += f" ({resolved.name!r})"

    if not resolved.tool_results:
        raise ToolResultMatchError(
            f"{step_label} has no tool result to match against"
        )

    rendered = [_stringify_tool_result(r) for r in resolved.tool_results]

    if substrings is not None:
        missing_per_result = []
        for r in rendered:
            missing = _missing_substrings(r, substrings, case_sensitive)
            if not missing:
                return
            missing_per_result.append(missing)
        header, detail = _contains_failure(single, case_sensitive, missing_per_result[0])
        if any(m != missing_per_result[0] for m in missing_per_result):
            # Results miss different subsets, so there is no single "missing" list to report.
            detail = f"  Expected:  {substrings!r}"
        raise ToolResultMatchError(
            f"{step_label} has no tool result containing {header}\n"
            f"\n"
            f"{detail}\n"
            f"  Results:   {[_truncate(r) for r in rendered]}"
        )

    # matches is not None
    if any(re.search(matches, r) for r in rendered):
        return
    raise ToolResultMatchError(
        f"{step_label} has no tool result matching pattern\n"
        f"\n"
        f"  Pattern:  {matches!r}\n"
        f"  Results:  {[_truncate(r) for r in rendered]}"
    )


def _truncate(value: str, limit: int = 200) -> str:
    """Length-bound a string for inclusion in an error message."""
    return value if len(value) <= limit else value[:limit] + "…"


@checked
def assert_retry_count(
    result: ExecutionResult,
    tool_name: str,
    max_retries: Optional[int] = None,
    *,
    tag: Optional[str] = None,
    **deprecated: int,
) -> None:
    """Verify a tool was retried no more than ``max_retries`` times (retry budget).

    Retries are inferred structurally from the flattened tool-call sequence: each maximal run of consecutive calls to ``tool_name`` of length ``L`` counts as ``L - 1`` retries.  The assertion compares the largest such retry count across all runs against ``max_retries``.  Retries are never inferred from free-form LLM text.

    Args:
        tool_name: The tool whose retries to bound.
        max_retries: Maximum allowed retries (non-negative int). ``max=`` is the old name, deprecated.

    Raises:
        RetryBudgetError: When the observed retry count exceeds ``max_retries``.
    """
    __tracebackhide__ = True
    if "max" in deprecated:
        _deprecated("assert_retry_count(max=...)", "max_retries=", stacklevel=4)  # past the checked wrapper
        if max_retries is not None:
            raise TypeError("assert_retry_count() got both max_retries and max")
        max_retries = deprecated.pop("max")
    if deprecated:
        raise TypeError(f"assert_retry_count() got an unexpected keyword argument {next(iter(deprecated))!r}")
    if max_retries is None:
        raise TypeError("assert_retry_count() missing required argument: 'max_retries'")
    limit = max_retries
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError(
            f"assert_retry_count requires max_retries to be a non-negative int, got {limit!r}"
        )

    observed_max_retries = 0
    run_length = 0
    for tc in result.tool_calls:
        if tc.name == tool_name:
            run_length += 1
            retries = run_length - 1
            if retries > observed_max_retries:
                observed_max_retries = retries
        else:
            run_length = 0

    if observed_max_retries > limit:
        raise RetryBudgetError(
            tool_name=tool_name,
            observed=observed_max_retries,
            limit=limit,
        )


# ---------------------------------------------------------------------------
# Handoffs between agents
# ---------------------------------------------------------------------------


def _agent_matches(expected: Any, actual: Any) -> bool:
    """Compare agent names as handoff tool names spell them (``Billing Agent`` matches ``billing_agent``).

    A cassette only knows the names in ``transfer_to_<agent>`` tool calls, which frameworks normalize, so one test works against both a cassette and a framework adapter. ``ANY`` and ``MATCHES`` apply as usual.
    """
    if isinstance(expected, str) and isinstance(actual, str):
        return _same_agent(expected, actual)
    return bool(expected == actual)  # expected on the left, so ANY / MATCHES apply


def _handoff_matches(expected: Handoff, actual: Handoff) -> bool:
    return (
        _agent_matches(expected.from_agent, actual.from_agent)
        and _agent_matches(expected.to_agent, actual.to_agent)
        and (expected.step is None or expected.step == actual.step)
    )


@checked
def assert_handoffs(
    result: ExecutionResult,
    expected: list[Handoff],
    order: OrderMode = OrderMode.EXACT,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify the handoffs between agents in a multi-agent run.

    Handoffs are read from ``result.handoffs``: changes of agent the framework adapters report, or, in a cassette, tool calls named ``transfer_to_<agent>`` / ``transfer_back_to_<agent>`` and Google ADK's ``transfer_to_agent``. ``from_agent`` and ``to_agent`` accept ``ANY`` and ``MATCHES``. ``order`` works as in :func:`assert_tool_calls`: ``EXACT`` (the default) compares the whole sequence, ``IN_ORDER`` allows other handoffs in between, ``ANY_ORDER`` only requires each expected handoff to happen.

    In a cassette-recorded run the first agent has no name to read, so its handoffs have ``from_agent=None``; use ``ANY`` there or build the result with a framework adapter.

    Raises:
        HandoffError: When the handoffs do not match.
    """
    __tracebackhide__ = True
    actual = result.handoffs
    if order == OrderMode.EXACT:
        ok = len(expected) == len(actual) and all(_handoff_matches(e, a) for e, a in zip(expected, actual))
    elif order == OrderMode.IN_ORDER:
        it = iter(actual)
        ok = all(any(_handoff_matches(e, a) for a in it) for e in expected)
    else:  # OrderMode.ANY_ORDER — OrderMode is a closed enum
        ok = all(any(_handoff_matches(e, a) for a in actual) for e in expected)
    if not ok:
        raise HandoffError(f"Handoffs do not match ({order.value})", expected=expected, actual=actual)


@checked
def assert_no_handoff(
    result: ExecutionResult,
    to_agent: Any = None,
    from_agent: Any = None,
    *,
    tag: Optional[str] = None,
) -> None:
    """Verify that no handoff goes to *to_agent* and/or comes from *from_agent*.

    At least one of them must be given; both narrow the check to handoffs between those two agents. Both accept ``ANY`` and ``MATCHES``.

    Raises:
        HandoffError: When a matching handoff happened.
    """
    __tracebackhide__ = True
    if to_agent is None and from_agent is None:
        raise ValueError("assert_no_handoff requires at least one of: to_agent, from_agent")
    found = [
        h
        for h in result.handoffs
        if (to_agent is None or _agent_matches(to_agent, h.to_agent))
        and (from_agent is None or _agent_matches(from_agent, h.from_agent))
    ]
    if found:
        raise HandoffError("Forbidden handoff happened", actual=found)


# ---------------------------------------------------------------------------
# Plain conditions
# ---------------------------------------------------------------------------


def assert_that(condition: Any, *, message: Optional[str] = None, tag: Optional[str] = None, name: Optional[str] = None) -> None:
    """Verify a plain condition, as agentverify's other assertions do: during a live run it is recorded and the run goes on, so it gets its own pass rate.

    Args:
        condition: The condition, or a plain (not async) function of no arguments returning it. An exception from the function, or from judging the value's truth, counts as a failure, so a check that cannot be evaluated on one run does not stop the others.
        message: What failed, for the error and the results file.
        tag: A label for the live-run report, as on every assertion.
        name: The assertion's name in the live-run report and the results file (``A-presence-4``), instead of ``assert_that#n``: non-empty text without ``#``, not starting with ``assert_``. A name used again in the test gets ``#2``, ``#3``.

    Raises:
        ConditionError: When the condition is false or raises (outside a live run).
    """
    __tracebackhide__ = True
    import inspect

    from agentverify.errors import ConditionError

    if name is not None and (not isinstance(name, str) or not name or "#" in name or name.startswith("assert_")):
        raise ValueError(f"assert_that's name= must be non-empty text, without '#' and not starting with 'assert_', so it names one assertion in the report; got {name!r}")
    label = f" ({name})" if name else ""
    note = f": {message}" if message else ""
    try:
        value = condition() if callable(condition) else condition
        if inspect.isawaitable(value):
            if inspect.iscoroutine(value):
                value.close()
            raise TypeError("assert_that takes a value or a plain function; await an async condition first and pass its result")
        holds = bool(value)
    except TypeError as exc:
        if "await an async condition" in str(exc):
            raise
        raise ConditionError(f"the condition{label} raised TypeError: {exc}{note}") from exc
    except Exception as exc:
        raise ConditionError(f"the condition{label} raised {type(exc).__name__}: {exc}{note}") from exc
    if not holds:
        raise ConditionError(f"the condition{label} is false{note}")


assert_that._named = True  # type: ignore[attr-defined]  # the live-run report uses its name= argument
assert_that = checked(assert_that)


# ---------------------------------------------------------------------------
# Temporal rules
# ---------------------------------------------------------------------------


@checked
def assert_trajectory(source: Any, *rules: Rule, tag: Optional[str] = None) -> None:
    """Verify that a trace keeps every temporal rule (``agentverify.temporal``).

    Args:
        source: A ``Trace``, an ``ExecutionResult`` (from a cassette, a framework adapter, or ``from_otel``), a JSON Lines path, or events (see ``from_events``).
        *rules: The rules, such as ``before(...)``, ``after(...)``, ``never(...)``, ``eventually(...)``, ``once_per(...)``.

    Raises:
        TemporalRuleError: With every violation of every rule.
        ValueError: When no rule is given, or a rule with ``within=`` meets an event with no time.
    """
    __tracebackhide__ = True
    from agentverify.errors import TemporalRuleError
    from agentverify.events import as_trace
    from agentverify.temporal import Rule, check

    if not rules:
        raise ValueError("assert_trajectory needs at least one rule")
    for rule in rules:
        if not isinstance(rule, Rule):
            raise TypeError(f"assert_trajectory takes rules from agentverify.temporal, got {type(rule).__name__}")
    trace = as_trace(source)
    violations = check(trace, rules)
    if violations:
        raise TemporalRuleError(violations, len(trace))


def check_trajectory(source: Any, *rules: Rule) -> list[Violation]:
    """The violations of temporal rules in a trace, without raising: for counting them, as in a daily check of production records.

    Takes what ``assert_trajectory`` takes. Each ``Violation`` has the rule's title (``rule``), the ``name=`` it was given (``rule_name``), the event's position and description, and the reason.

    Raises:
        ValueError: When no rule is given, or a rule with ``within=`` meets an event with no time.
    """
    from agentverify.events import as_trace
    from agentverify.temporal import Rule, check

    if not rules:
        raise ValueError("check_trajectory needs at least one rule")
    for rule in rules:
        if not isinstance(rule, Rule):
            raise TypeError(f"check_trajectory takes rules from agentverify.temporal, got {type(rule).__name__}")
    return check(as_trace(source), rules)


def rule_coverage(source: Any, *rules: Rule) -> list[RuleCoverage]:
    """How much of a trace each rule looked at, to find rules that passed without checking anything: for each rule, a ``RuleCoverage`` with how many events each of its patterns matched (``counts``: ``{"first": 2, "then": 0}``), and ``vacuous``, true when the pattern the rule checks matched none (``then`` of ``before``, ``trigger`` of ``after`` and ``never_after``, ``open`` of ``never_between``, ``start`` of ``exclusive``, ``pattern`` of ``once_per``; never for ``never`` and ``eventually``).

    Takes what ``assert_trajectory`` takes.
    """
    from agentverify.events import as_trace
    from agentverify.temporal import Rule, coverage

    if not rules:
        raise ValueError("rule_coverage needs at least one rule")
    for rule in rules:
        if not isinstance(rule, Rule):
            raise TypeError(f"rule_coverage takes rules from agentverify.temporal, got {type(rule).__name__}")
    return coverage(as_trace(source), rules)
