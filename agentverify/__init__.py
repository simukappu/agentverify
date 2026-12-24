"""agentverify: test AI agents deterministically in CI, measure them on the live model, and verify their runs against rules.

Public API re-exports for convenient access::

    from agentverify import (
        ToolCall, ExecutionResult, Step, TokenUsage,
        ANY, MATCHES, OrderMode,
        assert_tool_calls, assert_cost, assert_no_tool_call,
        assert_final_output, assert_latency, assert_all,
        assert_step, assert_step_output, assert_step_uses_result_from,
        step_probe,
        LLMCassetteRecorder, CassetteMode, cassette_tool,
        MockLLM, mock_response,
    )

Framework adapters::

    from agentverify.frameworks.strands import from_strands
    from agentverify.frameworks.langchain import from_langchain
    from agentverify.frameworks.langgraph import from_langgraph
    from agentverify.frameworks.openai_agents import from_openai_agents
    from agentverify.frameworks.pydantic_ai import from_pydantic_ai
    from agentverify.frameworks.google_adk import from_google_adk
    from agentverify.frameworks.crewai import from_crewai

Traces from any framework that exports OpenTelemetry spans::

    from agentverify import from_otel  # also agentverify.traces.from_otel
"""

from agentverify.traces import from_otel
from agentverify.assertions import (
    assert_all,
    assert_cost,
    assert_final_output,
    assert_handoffs,
    assert_latency,
    assert_no_handoff,
    assert_no_tool_call,
    assert_no_tool_errors,
    assert_retry_count,
    assert_step,
    assert_step_output,
    assert_step_uses_result_from,
    assert_tool_calls,
    assert_tool_calls_allowed,
    assert_that,
    assert_trajectory,
    check_trajectory,
    rule_coverage,
    assert_tool_invocation_succeeded,
    assert_tool_result_matches,
)
from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder, OnMissingRequest
from agentverify.cassette.sanitize import DEFAULT_PATTERNS, SanitizePattern
from agentverify.calibration import CalibrationReport, JudgePair, calibrate_judge
from agentverify.cassette.diff import cassette_diff
from agentverify.authorization import assert_tool_calls_authorized
from agentverify.events import Event, Trace, from_events
from agentverify.stats import DetectionPower, detection_power
from agentverify.cassette.mutate import AppliedMutation, ToolResultMutation, mutate_cassette
from agentverify.cassette.texts import iter_request_texts
from agentverify.credentials import assert_no_credential_urls
from agentverify.cassette.tools import cassette_tool
from agentverify.errors import (
    AgentVerifyError,
    ConditionError,
    TemporalRuleError,
    ToolAuthorizationError,
    CassetteDriftError,
    CassetteExpiredError,
    CassetteNotFoundError,
    CassetteMissingRequestError,
    CassetteRequestMismatchError,
    CassetteToolMismatchError,
    CredentialURLError,
    CassetteUnsupportedCallError,
    CostBudgetError,
    FinalOutputError,
    HandoffError,
    LatencyBudgetError,
    MultipleAssertionError,
    RetryBudgetError,
    SafetyRuleViolationError,
    StepAgentError,
    StepDependencyError,
    StepIndexError,
    StepNameAmbiguousError,
    StepNameNotFoundError,
    StepOutputError,
    ToolCallSequenceError,
    ToolInvocationError,
    ToolPolicyError,
    ToolResultMatchError,
)
from agentverify._checks import raising
from agentverify.pricing import Price, Prices, estimate_cost, load_prices
from agentverify.matchers import ANY, BETWEEN, GE, GT, LE, LT, MATCHES, NONE_OF, ONE_OF, OrderMode
from agentverify.temporal import AGE_AT_MOST, RuleCoverage, Violation
from agentverify.mocking import MockLLM, mock_response
from agentverify.models import ExecutionResult, Handoff, Step, TokenUsage, ToolCall
from agentverify.probe import ProbeHandle, step_probe

__all__ = [
    "assert_trajectory",
    "assert_that",
    "raising",
    "estimate_cost",
    "load_prices",
    "Price",
    "Prices",
    "ConditionError",
    "check_trajectory",
    "Violation",
    "rule_coverage",
    "RuleCoverage",
    "assert_tool_calls_authorized",
    "Trace",
    "Event",
    "from_events",
    "TemporalRuleError",
    "ToolAuthorizationError",
    "AgentVerifyError",
    "ToolCallSequenceError",
    "SafetyRuleViolationError",
    "CostBudgetError",
    "LatencyBudgetError",
    "FinalOutputError",
    "MultipleAssertionError",
    "OnMissingRequest",
    # Data models
    "ToolCall",
    "ExecutionResult",
    "Step",
    "TokenUsage",
    "Handoff",
    # Matchers
    "ANY",
    "MATCHES",
    "LT",
    "LE",
    "GT",
    "GE",
    "BETWEEN",
    "ONE_OF",
    "NONE_OF",
    "AGE_AT_MOST",
    "OrderMode",
    # Assertions
    "assert_tool_calls",
    "assert_tool_calls_allowed",
    "assert_cost",
    "assert_latency",
    "assert_no_tool_call",
    "assert_final_output",
    "assert_all",
    "assert_step",
    "assert_step_output",
    "assert_step_uses_result_from",
    # Tool result assertions (tool invocation outcome)
    "assert_tool_invocation_succeeded",
    "assert_no_tool_errors",
    "assert_tool_result_matches",
    "assert_retry_count",
    # Multi-agent handoffs
    "assert_handoffs",
    "assert_no_handoff",
    "HandoffError",
    "StepAgentError",
    # step_probe
    "step_probe",
    "ProbeHandle",
    # Cassette
    "LLMCassetteRecorder",
    "CassetteMode",
    "CassetteDriftError",
    "CassetteExpiredError",
    "CassetteNotFoundError",
    "from_otel",
    "CassetteMissingRequestError",
    "CassetteRequestMismatchError",
    "CassetteUnsupportedCallError",
    "CassetteToolMismatchError",
    "CredentialURLError",
    "cassette_tool",
    "iter_request_texts",
    "cassette_diff",
    "mutate_cassette",
    "ToolResultMutation",
    "AppliedMutation",
    "calibrate_judge",
    "JudgePair",
    "CalibrationReport",
    "detection_power",
    "DetectionPower",
    "assert_no_credential_urls",
    "SanitizePattern",
    "DEFAULT_PATTERNS",
    # Mocking
    "MockLLM",
    "mock_response",
    # Step errors
    "StepIndexError",
    "StepNameNotFoundError",
    "StepNameAmbiguousError",
    "StepOutputError",
    "StepDependencyError",
    # Tool result errors
    "ToolInvocationError",
    "ToolPolicyError",
    "ToolResultMatchError",
    "RetryBudgetError",
]
