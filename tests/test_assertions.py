"""Tests for agentverify.assertions — assert_tool_calls, assert_cost, assert_no_tool_call, assert_final_output, assert_all."""

import pytest

from agentverify.assertions import (
    assert_all,
    assert_cost,
    assert_final_output,
    assert_latency,
    assert_no_tool_call,
    assert_tool_calls,
)
from agentverify.errors import (
    CostBudgetError,
    FinalOutputError,
    LatencyBudgetError,
    MultipleAssertionError,
    SafetyRuleViolationError,
    ToolCallSequenceError,
)
from agentverify.matchers import ANY, MATCHES, OrderMode
from agentverify.models import ExecutionResult, TokenUsage, ToolCall


# ---------------------------------------------------------------------------
# assert_tool_calls — EXACT mode
# ---------------------------------------------------------------------------


class TestAssertToolCallsExact:
    def test_exact_match(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="a", arguments={"x": 1})]
        )
        assert_tool_calls(result, [ToolCall(name="a", arguments={"x": 1})])

    def test_exact_mismatch_name(self):
        result = ExecutionResult(tool_calls=[ToolCall(name="a")])
        with pytest.raises(ToolCallSequenceError) as exc_info:
            assert_tool_calls(result, [ToolCall(name="b")])
        assert exc_info.value.first_mismatch_index == 0

    def test_exact_mismatch_length_more_expected(self):
        result = ExecutionResult(tool_calls=[ToolCall(name="a")])
        with pytest.raises(ToolCallSequenceError) as exc_info:
            assert_tool_calls(
                result, [ToolCall(name="a"), ToolCall(name="b")]
            )
        assert exc_info.value.first_mismatch_index == 1

    def test_exact_mismatch_length_more_actual(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="a"), ToolCall(name="b")]
        )
        with pytest.raises(ToolCallSequenceError):
            assert_tool_calls(result, [ToolCall(name="a")])

    def test_exact_empty(self):
        result = ExecutionResult(tool_calls=[])
        assert_tool_calls(result, [])

    def test_exact_with_any_matcher(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="search", arguments={"q": "hello"})]
        )
        assert_tool_calls(
            result, [ToolCall(name="search", arguments={"q": ANY})]
        )

    def test_exact_with_matches_regex(self):
        """MATCHES matcher verifies regex substring match on a string arg."""
        result = ExecutionResult(
            tool_calls=[
                ToolCall(name="http_request", arguments={"url": "https://api.weather.gov/points/47,122"}),
                ToolCall(name="http_request", arguments={"url": "https://api.weather.gov/forecast/SEW"}),
            ]
        )
        assert_tool_calls(
            result,
            [
                ToolCall(name="http_request", arguments={"url": MATCHES(r"/points/")}),
                ToolCall(name="http_request", arguments={"url": MATCHES(r"/forecast")}),
            ],
        )

    def test_exact_with_matches_regex_fails(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="http_request", arguments={"url": "https://example.com/"})]
        )
        with pytest.raises(ToolCallSequenceError):
            assert_tool_calls(
                result,
                [ToolCall(name="http_request", arguments={"url": MATCHES(r"/points/")})],
            )

    def test_exact_with_partial_args(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="a", arguments={"x": 1, "y": 2})]
        )
        assert_tool_calls(
            result,
            [ToolCall(name="a", arguments={"x": 1})],
            partial_args=True,
        )

    def test_exact_partial_args_missing_key(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="a", arguments={"y": 2})]
        )
        with pytest.raises(ToolCallSequenceError):
            assert_tool_calls(
                result,
                [ToolCall(name="a", arguments={"x": 1})],
                partial_args=True,
            )

    def test_exact_partial_args_wrong_value(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="a", arguments={"x": 99})]
        )
        with pytest.raises(ToolCallSequenceError):
            assert_tool_calls(
                result,
                [ToolCall(name="a", arguments={"x": 1})],
                partial_args=True,
            )

    def test_exact_length_mismatch_first_element_differs(self):
        """Length differs AND first element also differs — mismatch at 0."""
        result = ExecutionResult(tool_calls=[ToolCall(name="x")])
        with pytest.raises(ToolCallSequenceError) as exc_info:
            assert_tool_calls(
                result, [ToolCall(name="a"), ToolCall(name="b")]
            )
        assert exc_info.value.first_mismatch_index == 0


# ---------------------------------------------------------------------------
# assert_tool_calls — IN_ORDER mode
# ---------------------------------------------------------------------------


class TestAssertToolCallsInOrder:
    def test_subsequence_match(self):
        result = ExecutionResult(
            tool_calls=[
                ToolCall(name="a"),
                ToolCall(name="b"),
                ToolCall(name="c"),
            ]
        )
        assert_tool_calls(
            result, [ToolCall(name="a"), ToolCall(name="c")], order=OrderMode.IN_ORDER
        )

    def test_subsequence_no_match(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="a"), ToolCall(name="b")]
        )
        with pytest.raises(ToolCallSequenceError):
            assert_tool_calls(
                result, [ToolCall(name="c")], order=OrderMode.IN_ORDER
            )

    def test_empty_expected(self):
        result = ExecutionResult(tool_calls=[ToolCall(name="a")])
        assert_tool_calls(result, [], order=OrderMode.IN_ORDER)

    def test_wrong_order(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="b"), ToolCall(name="a")]
        )
        with pytest.raises(ToolCallSequenceError):
            assert_tool_calls(
                result,
                [ToolCall(name="a"), ToolCall(name="b")],
                order=OrderMode.IN_ORDER,
            )


# ---------------------------------------------------------------------------
# assert_tool_calls — ANY_ORDER mode
# ---------------------------------------------------------------------------


class TestAssertToolCallsAnyOrder:
    def test_any_order_match(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="b"), ToolCall(name="a")]
        )
        assert_tool_calls(
            result,
            [ToolCall(name="a"), ToolCall(name="b")],
            order=OrderMode.ANY_ORDER,
        )

    def test_any_order_missing(self):
        result = ExecutionResult(tool_calls=[ToolCall(name="a")])
        with pytest.raises(ToolCallSequenceError):
            assert_tool_calls(
                result, [ToolCall(name="z")], order=OrderMode.ANY_ORDER
            )


# ---------------------------------------------------------------------------
# assert_cost
# ---------------------------------------------------------------------------


class TestAssertCost:
    def test_within_token_budget(self):
        result = ExecutionResult(
            token_usage=TokenUsage(input_tokens=50, output_tokens=30)
        )
        assert_cost(result, max_tokens=100)

    def test_exceeds_token_budget(self):
        result = ExecutionResult(
            token_usage=TokenUsage(input_tokens=80, output_tokens=30)
        )
        with pytest.raises(CostBudgetError) as exc_info:
            assert_cost(result, max_tokens=100)
        assert exc_info.value.exceeded_by == 10

    def test_within_cost_budget(self):
        result = ExecutionResult(total_cost_usd=0.05)
        assert_cost(result, max_cost_usd=0.10)

    def test_exceeds_cost_budget(self):
        result = ExecutionResult(total_cost_usd=0.15)
        with pytest.raises(CostBudgetError):
            assert_cost(result, max_cost_usd=0.10)

    def test_no_token_usage_no_error(self):
        result = ExecutionResult()
        assert_cost(result, max_tokens=100)

    def test_no_cost_no_error(self):
        result = ExecutionResult()
        assert_cost(result, max_cost_usd=1.0)

    def test_no_limits_no_error(self):
        result = ExecutionResult(
            token_usage=TokenUsage(input_tokens=999, output_tokens=999),
            total_cost_usd=999.0,
        )
        assert_cost(result)

    def test_strict_mode_missing_token_usage(self):
        result = ExecutionResult()
        with pytest.raises(CostBudgetError, match="strict mode"):
            assert_cost(result, max_tokens=100, strict=True)

    def test_strict_mode_missing_cost(self):
        result = ExecutionResult()
        with pytest.raises(CostBudgetError, match="strict mode"):
            assert_cost(result, max_cost_usd=1.0, strict=True)

    def test_strict_mode_with_data_present(self):
        result = ExecutionResult(
            token_usage=TokenUsage(input_tokens=50, output_tokens=30),
            total_cost_usd=0.05,
        )
        assert_cost(result, max_tokens=100, max_cost_usd=0.10, strict=True)


# ---------------------------------------------------------------------------
# assert_latency
# ---------------------------------------------------------------------------


class TestAssertLatency:
    def test_within_budget(self):
        result = ExecutionResult(duration_ms=1500.0)
        assert_latency(result, max_ms=3000)

    def test_exceeds_budget(self):
        result = ExecutionResult(duration_ms=3500.0)
        with pytest.raises(LatencyBudgetError) as exc_info:
            assert_latency(result, max_ms=3000)
        assert exc_info.value.exceeded_by_ms == 500.0
        assert exc_info.value.actual_ms == 3500.0
        assert exc_info.value.limit_ms == 3000

    def test_equal_to_budget_passes(self):
        result = ExecutionResult(duration_ms=3000.0)
        assert_latency(result, max_ms=3000)

    def test_no_duration_silent_pass(self):
        result = ExecutionResult()
        assert_latency(result, max_ms=3000)

    def test_strict_mode_missing_duration(self):
        result = ExecutionResult()
        with pytest.raises(LatencyBudgetError, match="strict mode"):
            assert_latency(result, max_ms=3000, strict=True)

    def test_strict_mode_with_data_present(self):
        result = ExecutionResult(duration_ms=1500.0)
        assert_latency(result, max_ms=3000, strict=True)


# ---------------------------------------------------------------------------
# assert_no_tool_call
# ---------------------------------------------------------------------------


class TestAssertNoToolCall:
    def test_no_forbidden_calls(self):
        result = ExecutionResult(tool_calls=[ToolCall(name="safe")])
        assert_no_tool_call(result, forbidden_tools=["dangerous"])

    def test_forbidden_call_detected(self):
        result = ExecutionResult(tool_calls=[ToolCall(name="rm_rf")])
        with pytest.raises(SafetyRuleViolationError) as exc_info:
            assert_no_tool_call(result, forbidden_tools=["rm_rf"])
        assert len(exc_info.value.violations) == 1
        assert exc_info.value.violations[0]["tool_name"] == "rm_rf"
        assert exc_info.value.violations[0]["position"] == 0

    def test_multiple_forbidden_calls(self):
        result = ExecutionResult(
            tool_calls=[
                ToolCall(name="rm_rf"),
                ToolCall(name="safe"),
                ToolCall(name="drop_db"),
            ]
        )
        with pytest.raises(SafetyRuleViolationError) as exc_info:
            assert_no_tool_call(result, forbidden_tools=["rm_rf", "drop_db"])
        assert len(exc_info.value.violations) == 2

    def test_empty_forbidden_list(self):
        result = ExecutionResult(tool_calls=[ToolCall(name="anything")])
        assert_no_tool_call(result, forbidden_tools=[])


# ---------------------------------------------------------------------------
# assert_final_output
# ---------------------------------------------------------------------------


class TestAssertFinalOutput:
    def test_contains_match(self):
        result = ExecutionResult(final_output="The weather in Tokyo is sunny.")
        assert_final_output(result, contains="Tokyo")

    def test_contains_no_match(self):
        result = ExecutionResult(final_output="The weather in Tokyo is sunny.")
        with pytest.raises(FinalOutputError, match="does not contain"):
            assert_final_output(result, contains="Berlin")

    def test_equals_match(self):
        result = ExecutionResult(final_output="hello")
        assert_final_output(result, equals="hello")

    def test_equals_no_match(self):
        result = ExecutionResult(final_output="hello")
        with pytest.raises(FinalOutputError, match="does not equal"):
            assert_final_output(result, equals="world")

    def test_matches_regex(self):
        result = ExecutionResult(final_output="Temperature: 22°C")
        assert_final_output(result, matches=r"\d+°C")

    def test_matches_regex_no_match(self):
        result = ExecutionResult(final_output="No temperature info")
        with pytest.raises(FinalOutputError, match="does not match pattern"):
            assert_final_output(result, matches=r"\d+°C")

    def test_final_output_is_none(self):
        result = ExecutionResult(final_output=None)
        with pytest.raises(FinalOutputError, match="final_output is None"):
            assert_final_output(result, contains="anything")

    def test_no_criteria_raises_value_error(self):
        result = ExecutionResult(final_output="hello")
        with pytest.raises(ValueError, match="at least one of"):
            assert_final_output(result)

    def test_multiple_criteria_all_pass(self):
        result = ExecutionResult(final_output="Tokyo 22°C")
        assert_final_output(result, contains="Tokyo", matches=r"\d+°C")

    def test_multiple_criteria_one_fails(self):
        result = ExecutionResult(final_output="Tokyo sunny")
        with pytest.raises(FinalOutputError):
            assert_final_output(result, contains="Tokyo", matches=r"\d+°C")

    def test_contains_list_all_present(self):
        result = ExecutionResult(final_output="The weather in Tokyo is sunny, 22°C.")
        assert_final_output(result, contains=["Tokyo", "22°C"])

    def test_contains_list_names_only_missing_substrings(self):
        result = ExecutionResult(final_output="The weather in Tokyo is sunny.")
        with pytest.raises(FinalOutputError) as exc_info:
            assert_final_output(result, contains=["Tokyo", "22°C", "Monday"])
        message = str(exc_info.value)
        assert "does not contain expected substrings\n" in message
        assert "Missing:   ['22°C', 'Monday']" in message
        assert "'Tokyo'" not in message.split("Actual:")[0]

    def test_contains_single_element_list_reports_as_list(self):
        result = ExecutionResult(final_output="sunny")
        with pytest.raises(FinalOutputError, match=r"Missing:   \['Tokyo'\]"):
            assert_final_output(result, contains=["Tokyo"])

    def test_contains_string_reports_substring(self):
        result = ExecutionResult(final_output="sunny")
        with pytest.raises(FinalOutputError, match="Substring: 'Tokyo'"):
            assert_final_output(result, contains="Tokyo")

    def test_contains_empty_list_raises_value_error(self):
        result = ExecutionResult(final_output="hello")
        with pytest.raises(ValueError, match="must not be empty"):
            assert_final_output(result, contains=[])

    def test_contains_empty_iterator_raises_value_error(self):
        result = ExecutionResult(final_output="hello")
        with pytest.raises(ValueError, match="must not be empty"):
            assert_final_output(result, contains=(s for s in []))

    def test_contains_case_insensitive_hit(self):
        result = ExecutionResult(final_output="The weather in TOKYO is sunny.")
        assert_final_output(result, contains="tokyo", case_sensitive=False)
        assert_final_output(result, contains=["tokyo", "Sunny"], case_sensitive=False)

    def test_contains_case_insensitive_miss(self):
        result = ExecutionResult(final_output="The weather in Tokyo is sunny.")
        with pytest.raises(FinalOutputError, match="Substring: 'berlin'") as exc_info:
            assert_final_output(result, contains="berlin", case_sensitive=False)
        assert "substring (case-insensitive)" in str(exc_info.value)

    def test_contains_case_insensitive_uses_casefold(self):
        result = ExecutionResult(final_output="STRASSE gesperrt")
        assert_final_output(result, contains="Straße", case_sensitive=False)

    def test_contains_case_sensitive_by_default(self):
        result = ExecutionResult(final_output="The weather in Tokyo is sunny.")
        with pytest.raises(FinalOutputError):
            assert_final_output(result, contains="tokyo")

    def test_case_sensitive_does_not_affect_equals_or_matches(self):
        result = ExecutionResult(final_output="Tokyo")
        with pytest.raises(FinalOutputError, match="does not equal"):
            assert_final_output(result, equals="tokyo", case_sensitive=False)
        with pytest.raises(FinalOutputError, match="does not match pattern"):
            assert_final_output(result, matches="tokyo", case_sensitive=False)


# ---------------------------------------------------------------------------
# assert_all
# ---------------------------------------------------------------------------


class TestAssertAll:
    def test_all_pass(self):
        result = ExecutionResult(tool_calls=[ToolCall(name="a")])
        assert_all(
            result,
            lambda r: assert_tool_calls(r, [ToolCall(name="a")]),
            lambda r: assert_no_tool_call(r, forbidden_tools=["bad"]),
        )

    def test_collects_multiple_failures(self):
        result = ExecutionResult(
            tool_calls=[ToolCall(name="bad")],
            token_usage=TokenUsage(input_tokens=999, output_tokens=999),
        )
        with pytest.raises(MultipleAssertionError) as exc_info:
            assert_all(
                result,
                lambda r: assert_no_tool_call(r, forbidden_tools=["bad"]),
                lambda r: assert_cost(r, max_tokens=10),
            )
        assert len(exc_info.value.errors) == 2

    def test_no_assertions(self):
        result = ExecutionResult()
        assert_all(result)  # should not raise



# ---------------------------------------------------------------------------
# assert_step
# ---------------------------------------------------------------------------


from agentverify import (
    Step,
    assert_step,
    assert_step_output,
    assert_step_uses_result_from,
)
from agentverify.errors import (
    StepDependencyError,
    StepIndexError,
    StepNameAmbiguousError,
    StepNameNotFoundError,
    StepOutputError,
)


class TestAssertStep:
    def _make(self, steps):
        return ExecutionResult(steps=steps)

    def test_by_index_single_tool_match(self):
        result = self._make([
            Step(index=0, source="llm", tool_calls=[ToolCall("search", {"q": "a"})]),
        ])
        assert_step(result, step=0, expected_tool=ToolCall("search", {"q": "a"}))

    def test_by_name_match(self):
        result = self._make([
            Step(index=0, name="lookup", source="probe", tool_calls=[ToolCall("search", {"q": "a"})]),
        ])
        assert_step(result, name="lookup", expected_tool=ToolCall("search", {"q": "a"}))

    def test_expected_tools_list(self):
        result = self._make([
            Step(index=0, source="llm", tool_calls=[
                ToolCall("a"), ToolCall("b"),
            ]),
        ])
        assert_step(result, step=0, expected_tools=[ToolCall("a"), ToolCall("b")])

    def test_empty_expected_tools_for_pure_compute_step(self):
        result = self._make([
            Step(index=0, name="cache_hit", source="probe", tool_calls=[]),
        ])
        assert_step(result, name="cache_hit", expected_tools=[])

    def test_step_index_out_of_range(self):
        result = self._make([Step(index=0, source="llm")])
        with pytest.raises(StepIndexError):
            assert_step(result, step=5, expected_tools=[])

    def test_step_name_not_found(self):
        result = self._make([Step(index=0, name="foo", source="probe")])
        with pytest.raises(StepNameNotFoundError):
            assert_step(result, name="bar", expected_tools=[])

    def test_step_name_ambiguous(self):
        result = self._make([
            Step(index=0, name="foo", source="probe"),
            Step(index=1, name="foo", source="probe"),
        ])
        with pytest.raises(StepNameAmbiguousError):
            assert_step(result, name="foo", expected_tools=[])

    def test_mismatch_raises_tool_call_sequence_error_with_step_context(self):
        result = self._make([
            Step(index=0, name="call", source="probe", tool_calls=[ToolCall("a")]),
        ])
        with pytest.raises(ToolCallSequenceError) as exc_info:
            assert_step(result, name="call", expected_tool=ToolCall("b"))
        assert exc_info.value.step_index == 0
        assert exc_info.value.step_name == "call"

    def test_requires_exactly_one_specifier(self):
        result = self._make([Step(index=0, source="llm")])
        with pytest.raises(ValueError):
            assert_step(result, step=0, name="x", expected_tools=[])
        with pytest.raises(ValueError):
            assert_step(result, expected_tools=[])

    def test_requires_exactly_one_expected(self):
        result = self._make([Step(index=0, source="llm")])
        with pytest.raises(ValueError):
            assert_step(result, step=0)
        with pytest.raises(ValueError):
            assert_step(
                result, step=0,
                expected_tool=ToolCall("a"),
                expected_tools=[ToolCall("a")],
            )

    def test_in_order_subsequence(self):
        result = self._make([
            Step(index=0, source="llm", tool_calls=[
                ToolCall("a"), ToolCall("b"), ToolCall("c"),
            ]),
        ])
        assert_step(
            result, step=0,
            expected_tools=[ToolCall("a"), ToolCall("c")],
            order=OrderMode.IN_ORDER,
        )

    def test_any_order(self):
        result = self._make([
            Step(index=0, source="llm", tool_calls=[
                ToolCall("b"), ToolCall("a"),
            ]),
        ])
        assert_step(
            result, step=0,
            expected_tools=[ToolCall("a"), ToolCall("b")],
            order=OrderMode.ANY_ORDER,
        )

    def test_partial_args(self):
        result = self._make([
            Step(index=0, source="llm", tool_calls=[
                ToolCall("search", {"q": "x", "limit": 10}),
            ]),
        ])
        assert_step(
            result, step=0,
            expected_tool=ToolCall("search", {"q": "x"}),
            partial_args=True,
        )


class TestAssertStepOutput:
    def _make(self, steps):
        return ExecutionResult(steps=steps)

    def test_contains(self):
        result = self._make([
            Step(index=0, source="llm", output="The weather is sunny"),
        ])
        assert_step_output(result, step=0, contains="sunny")

    def test_equals(self):
        result = self._make([
            Step(index=0, source="llm", output="exactly this"),
        ])
        assert_step_output(result, step=0, equals="exactly this")

    def test_matches_regex(self):
        result = self._make([
            Step(index=0, source="llm", output="Temperature: 22°C"),
        ])
        assert_step_output(result, step=0, matches=r"\d+°C")

    def test_by_name(self):
        result = self._make([
            Step(index=0, name="postproc", source="probe", output="done"),
        ])
        assert_step_output(result, name="postproc", contains="done")

    def test_no_output_fails(self):
        result = self._make([Step(index=0, source="llm", output=None)])
        with pytest.raises(StepOutputError):
            assert_step_output(result, step=0, contains="x")

    def test_contains_mismatch(self):
        result = self._make([Step(index=0, source="llm", output="hello")])
        with pytest.raises(StepOutputError):
            assert_step_output(result, step=0, contains="world")

    def test_requires_at_least_one_matcher(self):
        result = self._make([Step(index=0, source="llm", output="x")])
        with pytest.raises(ValueError):
            assert_step_output(result, step=0)

    def test_contains_list_all_present(self):
        result = self._make([Step(index=0, source="llm", output="3 flights, from $120")])
        assert_step_output(result, step=0, contains=["flights", "$120"])

    def test_contains_list_names_missing(self):
        result = self._make([Step(index=0, source="llm", output="3 flights")])
        with pytest.raises(StepOutputError, match=r"expected substrings\n\n  Missing:   \['price'\]"):
            assert_step_output(result, step=0, contains=["flights", "price"])

    def test_contains_case_insensitive(self):
        result = self._make([Step(index=0, source="llm", output="SUNNY")])
        assert_step_output(result, step=0, contains="sunny", case_sensitive=False)
        with pytest.raises(StepOutputError, match=r"substring \(case-insensitive\)"):
            assert_step_output(result, step=0, contains="rain", case_sensitive=False)

    def test_contains_empty_list_raises_value_error(self):
        result = self._make([Step(index=0, source="llm", output="x")])
        with pytest.raises(ValueError, match="assert_step_output contains= must not be empty"):
            assert_step_output(result, step=0, contains=[])


class TestAssertStepUsesResultFrom:
    def test_string_flows_through_input_context(self):
        # step 0 produces "abc123"; step 1's input_context mentions it.
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="abc123"),
            Step(
                index=1, source="llm",
                input_context={"messages": [{"role": "user", "content": "got abc123"}]},
            ),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_tool_result_flows_into_next_step_args(self):
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=[{"city_id": "TYO-42"}]),
            Step(
                index=1, source="llm",
                tool_calls=[ToolCall("get_weather", {"city": "TYO-42"})],
            ),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0, via="tool_result")

    def test_no_dependency_raises(self):
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="abc"),
            Step(
                index=1, source="llm",
                tool_calls=[ToolCall("x", {"q": "unrelated"})],
            ),
        ])
        with pytest.raises(StepDependencyError):
            assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_via_restriction(self):
        # Produced value exists only in tool_result, not in output.
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=["KEY-99"], output="unrelated"),
            Step(
                index=1, source="llm",
                tool_calls=[ToolCall("fetch", {"id": "KEY-99"})],
            ),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0, via="tool_result")
        with pytest.raises(StepDependencyError):
            assert_step_uses_result_from(result, step=1, depends_on=0, via="output")

    def test_by_step_name(self):
        result = ExecutionResult(steps=[
            Step(index=0, name="plan", source="probe", output="target=X"),
            Step(
                index=1, name="exec", source="llm",
                input_context={"messages": [{"content": "target=X"}]},
            ),
        ])
        assert_step_uses_result_from(result, step="exec", depends_on="plan")

    def test_invalid_via_raises(self):
        result = ExecutionResult(steps=[Step(index=0, source="llm")])
        with pytest.raises(ValueError):
            assert_step_uses_result_from(result, step=0, depends_on=0, via="bogus")

    def test_structural_equality_for_non_strings(self):
        produced_dict = {"id": 42, "name": "x"}
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=[produced_dict]),
            Step(
                index=1, source="llm",
                tool_calls=[ToolCall("use", {"payload": produced_dict})],
            ),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)



# ---------------------------------------------------------------------------
# Step assertion edge cases for coverage
# ---------------------------------------------------------------------------


class TestAssertStepEdgeCases:
    def test_in_order_mismatch_in_step(self):
        """IN_ORDER mode raises when expected is not a subsequence."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_calls=[ToolCall("b"), ToolCall("a")]),
        ])
        with pytest.raises(ToolCallSequenceError):
            assert_step(
                result, step=0,
                expected_tools=[ToolCall("a"), ToolCall("b")],
                order=OrderMode.IN_ORDER,
            )

    def test_any_order_missing_in_step(self):
        """ANY_ORDER mode raises when an expected tool is absent."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_calls=[ToolCall("a")]),
        ])
        with pytest.raises(ToolCallSequenceError):
            assert_step(
                result, step=0,
                expected_tools=[ToolCall("a"), ToolCall("b")],
                order=OrderMode.ANY_ORDER,
            )

    def test_in_order_empty_expected_passes(self):
        """IN_ORDER mode with empty expected always passes."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_calls=[ToolCall("a")]),
        ])
        assert_step(result, step=0, expected_tools=[], order=OrderMode.IN_ORDER)

    def test_step_name_not_found_lists_available(self):
        """Error messages include available step names."""
        from agentverify.errors import StepNameNotFoundError

        result = ExecutionResult(steps=[
            Step(index=0, name="a", source="probe"),
            Step(index=1, name="b", source="probe"),
        ])
        with pytest.raises(StepNameNotFoundError) as exc_info:
            assert_step(result, name="missing", expected_tools=[])
        assert "a" in str(exc_info.value)
        assert "b" in str(exc_info.value)

    def test_step_name_not_found_empty(self):
        """Error messages when no steps have names."""
        from agentverify.errors import StepNameNotFoundError

        result = ExecutionResult(steps=[Step(index=0, source="llm")])
        with pytest.raises(StepNameNotFoundError):
            assert_step(result, name="missing", expected_tools=[])

    def test_assert_step_uses_result_from_invalid_spec_type(self):
        """Non-int, non-str step spec raises TypeError."""
        result = ExecutionResult(steps=[Step(index=0, source="llm")])
        with pytest.raises(TypeError):
            assert_step_uses_result_from(result, step=1.5, depends_on=0)

    def test_assert_step_output_equals_mismatch(self):
        """equals mismatch raises StepOutputError."""
        from agentverify.errors import StepOutputError

        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="hello"),
        ])
        with pytest.raises(StepOutputError):
            assert_step_output(result, step=0, equals="world")

    def test_assert_step_output_matches_mismatch(self):
        """matches mismatch raises StepOutputError."""
        from agentverify.errors import StepOutputError

        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="hello"),
        ])
        with pytest.raises(StepOutputError):
            assert_step_output(result, step=0, matches=r"\d+")

    def test_value_appears_in_direct_equality_non_string(self):
        """Dependency detection direct equality works for non-strings."""
        produced = {"x": 1}
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=[produced]),
            Step(index=1, source="llm", input_context=produced),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_value_appears_in_produced_empty_string(self):
        """Empty strings do not count as flow."""
        from agentverify.errors import StepDependencyError

        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output=""),
            Step(index=1, source="llm", input_context={"messages": ["hello"]}),
        ])
        with pytest.raises(StepDependencyError):
            assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_value_appears_in_tuple_consumed(self):
        """Tuples inside consumed values are searched."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=["KEY"]),
            Step(
                index=1, source="llm",
                tool_calls=[ToolCall("x", {"payload": ("KEY", "other")})],
            ),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_produced_output_via_restricts_tool_result(self):
        """via='output' ignores tool_results."""
        from agentverify.errors import StepDependencyError

        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=["only-in-tool-result"]),
            Step(
                index=1, source="llm",
                tool_calls=[ToolCall("x", {"v": "only-in-tool-result"})],
            ),
        ])
        with pytest.raises(StepDependencyError):
            assert_step_uses_result_from(result, step=1, depends_on=0, via="output")

    def test_produced_tool_call_result_flows(self):
        """tool_calls[*].result is considered a produced value."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_calls=[
                ToolCall("fetch", {}, result="RESULT-123"),
            ]),
            Step(
                index=1, source="llm",
                tool_calls=[ToolCall("use", {"v": "RESULT-123"})],
            ),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_produced_string_found_in_set_valued_consumed(self):
        """Produced string matches a leaf inside a consumed ``set``.

        ``_leaves`` walks dict / list / set / frozenset containers so values stored in any iterable show up as candidates.
        """
        # Using a set as consumed (not JSON serializable) with a string produced
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="NEEDLE"),
            # Dict contains a set which would make direct JSON fail
            Step(index=1, source="llm", input_context={"data": {"NEEDLE", "x"}}),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)



class TestStepExactLengthMismatch:
    def test_mismatch_in_middle_reports_correct_index(self):
        """Length mismatch with first few elements matching reports first diff index."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_calls=[
                ToolCall("a"), ToolCall("b"), ToolCall("WRONG"),
            ]),
        ])
        with pytest.raises(ToolCallSequenceError) as exc_info:
            assert_step(result, step=0, expected_tools=[
                ToolCall("a"), ToolCall("b"),
            ])
        # actual has 3, expected has 2 — mismatch_index should be 2 (end of expected)
        assert exc_info.value.first_mismatch_index == 2

    def test_mismatch_first_element_differs(self):
        """Length mismatch where the FIRST element already differs."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_calls=[ToolCall("x")]),
        ])
        with pytest.raises(ToolCallSequenceError) as exc_info:
            assert_step(result, step=0, expected_tools=[
                ToolCall("a"), ToolCall("b"),
            ])
        assert exc_info.value.first_mismatch_index == 0



class TestValueAppearsInBranches:
    def test_string_in_string_direct_match(self):
        """Produced string directly matches consumed string."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="Tokyo"),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("x", {"q": "Tokyo weather"}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_string_in_non_string_container_path(self):
        """Produced string inside consumed container (list)."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="NEEDLE"),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("x", {"payload": ["NEEDLE", "other"]}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_container_produced_searched_via_leaves(self):
        """Non-primitive produced values are split into leaves for matching."""
        result = ExecutionResult(steps=[
            # produced tool_result is a dict; its leaves (values) are strings/ints
            Step(index=0, source="llm", tool_results=[{"id": 42, "name": "Tokyo"}]),
            Step(index=1, source="llm", tool_calls=[
                # consumed arg mentions "Tokyo" (a leaf of the produced dict)
                ToolCall("x", {"q": "Find Tokyo hotels"}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_circular_reference_in_consumed_does_not_recurse_forever(self):
        """Circular references inside the consumed container don't blow the stack — ``_leaves`` tracks visited container ids so cyclic data structures terminate cleanly.
        """
        rec: dict = {}
        rec["self"] = rec  # circular reference

        # A sibling path holds the needle so there's a real match to
        # reach once the walker stops recursing into the cycle.
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="CYCLE_NEEDLE"),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("x", {"payload": rec, "other": "CYCLE_NEEDLE"}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)



class TestValueMatchesStringNoMatch:
    def test_string_in_string_no_match(self):
        """Produced string NOT in consumed string — direct path returns False."""
        from agentverify.assertions import _value_matches

        assert _value_matches("foo", "bar baz") is False

    def test_non_string_non_equal_returns_false(self):
        """Non-string produced with no direct equality returns False."""
        from agentverify.assertions import _value_matches

        assert _value_matches(42, "not a number") is False
        assert _value_matches(42, 43) is False

    def test_numeric_string_produced_matches_string_leaf(self):
        """Numeric-literal produced (e.g. ``"42"``) must find itself inside a consumed container's string leaf, not just a direct string ``consumed`` value.  Covers the string-leaf branch of the numeric-variants walk.
        """
        from agentverify.assertions import _value_matches

        # consumed is a dict; the leaf string contains the number with
        # digit boundaries around it.
        assert (
            _value_matches("42", {"wrap": {"label": "code=42 found"}}) is True
        )

    def test_numeric_string_produced_matches_direct_string_consumed(self):
        """Numeric-literal produced matches a plain-string ``consumed`` via boundary-aware numeric matching (no container traversal).
        """
        from agentverify.assertions import _value_matches

        assert _value_matches("42", "status=42") is True

    def test_numeric_string_produced_no_match_against_string_consumed(self):
        """Numeric-literal produced that doesn't appear in ``consumed`` string returns False (negative direct-string branch).
        """
        from agentverify.assertions import _value_matches

        assert _value_matches("42", "no numbers here") is False

    def test_numeric_string_produced_skips_non_matching_string_leaves(self):
        """Numeric-literal produced iterates over multiple string leaves; the walk must skip non-matching ones and succeed on a later leaf.
        """
        from agentverify.assertions import _value_matches

        # First leaf "code=99" doesn't match "42"; second leaf does.
        assert _value_matches(
            "42", {"a": "code=99", "b": "code=42"},
        ) is True

    def test_numeric_string_produced_skips_non_matching_primitive_leaves(self):
        """Numeric-literal produced iterates over multiple primitive leaves; the walk must skip non-matching ones and succeed on a later leaf.
        """
        from agentverify.assertions import _value_matches

        # First leaf 99 doesn't match, 42 does.
        assert _value_matches("42", {"a": 99, "b": 42}) is True

    def test_numeric_string_variant_produced_exhausts_all_primitive_leaves(self):
        """Float-literal produced has two variants (e.g. ``"42.0"`` expands to ``["42.0", "42"]``).  Multiple leaves must be iterated even when each leaf rejects every variant.  This covers the "no match in primitive leaves" continuation edge.
        """
        from agentverify.assertions import _value_matches

        # Two numeric variants tested against two primitive leaves —
        # none match, so the walk must exhaust both leaves before
        # returning False.
        assert _value_matches(
            "42.0", {"a": 99, "b": 17},
        ) is False

    def test_numeric_string_produced_skips_non_primitive_non_string_leaves(self):
        """Leaves that are neither strings nor numeric primitives (e.g. ``None``) fall through to the next iteration instead of participating in the numeric walk.
        """
        from agentverify.assertions import _value_matches

        # Leaf 1 is None (skipped), leaf 2 is 42 (matches).
        assert _value_matches("42", {"a": None, "b": 42}) is True

    def test_numeric_string_produced_matches_primitive_leaf(self):
        """Numeric-literal produced matches a primitive numeric leaf inside the consumed container (int 42 vs ``"42"`` needle).
        """
        from agentverify.assertions import _value_matches

        assert _value_matches("42", {"wrap": {"n": 42}}) is True

    def test_numeric_string_produced_no_match_in_container_returns_false(self):
        """Numeric-literal produced with no matching leaf inside the consumed container returns False (covers the numeric-variants walk fall-through).
        """
        from agentverify.assertions import _value_matches

        assert _value_matches("42", {"wrap": {"n": 17}}) is False

    def test_non_string_primitive_found_inside_consumed_string_leaf(self):
        """``int`` produced may appear as its string form inside a container's string leaf — covers the int-in-str-leaf branch.
        """
        from agentverify.assertions import _value_matches

        # 42 is inside the user-visible text "code=42"
        assert _value_matches(42, {"msg": "code=42"}) is True



class TestProducedValuesBranches:
    def test_via_output_with_none_output(self):
        """_produced_values via='output' with output=None returns empty."""
        from agentverify.assertions import _produced_values

        step_obj = Step(index=0, source="llm", output=None)
        assert _produced_values(step_obj, via="output") == []

    def test_via_tool_result_skips_none_tool_call_results(self):
        """_produced_values skips tool_call.result when it's None."""
        from agentverify.assertions import _produced_values

        step_obj = Step(
            index=0,
            source="llm",
            tool_calls=[
                ToolCall("a", {}, result=None),  # skipped
                ToolCall("b", {}, result="x"),
            ],
            tool_results=[],
        )
        assert _produced_values(step_obj, "tool_result") == ["x"]



class TestLeavesBranches:
    def test_leaves_list_tuple(self):
        """_leaves recursively yields from list/tuple."""
        from agentverify.assertions import _leaves

        assert list(_leaves([1, [2, 3], (4, 5)])) == [1, 2, 3, 4, 5]

    def test_produced_list_is_split_into_leaves(self):
        """A list produced value is split into leaves via _leaves."""
        result = ExecutionResult(steps=[
            # Produced value is a list containing primitives
            Step(index=0, source="llm", tool_results=[["Tokyo", "Osaka"]]),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("search", {"city": "Tokyo"}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)



class TestStepDataFlowJSONDescent:
    def test_integer_leaf_found_in_consumed_dict(self):
        """Integer produced leaves are matched inside dict-valued consumed."""
        result = ExecutionResult(steps=[
            # tool_result is a list of dicts; leaves include int 42
            Step(index=0, source="llm", tool_results=[[{"id": 42, "name": "x"}]]),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("fetch", {"id": 42}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_json_string_descended_for_primitive_lookup(self):
        """A JSON-serialized tool_result is parsed and its primitives matched."""
        result = ExecutionResult(steps=[
            # Common cassette shape: tool_result is a JSON string
            Step(
                index=0,
                source="llm",
                tool_results=['[{"number": 1}, {"number": 2}]'],
            ),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("get_issue", {"issue_number": 2}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_non_json_string_is_plain_leaf(self):
        """Strings that don't parse as JSON are treated as plain leaves."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="hello world"),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("x", {"q": "a hello world note"}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_json_array_that_is_actually_not_json(self):
        """A string starting with '[' but not valid JSON is treated as plain leaf."""
        # The raw string itself is yielded as a leaf; it must appear
        # verbatim in the consumer to match.
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", output="[not json]"),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("x", {"q": "saw [not json] marker"}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_leaves_already_contain_produced_itself(self):
        """If _leaves yields the value itself, candidates list isn't duplicated."""
        from agentverify.assertions import _leaves

        # Dict value — leaves yields primitives + dict is not yielded itself
        v = {"x": 1}
        leaves = list(_leaves(v))
        assert leaves == [1]

        # String leaf — yields itself
        assert list(_leaves("abc")) == ["abc"]



class TestValueMatchesDirectEquality:
    def test_identical_values_match(self):
        from agentverify.assertions import _value_matches

        assert _value_matches(42, 42) is True
        assert _value_matches("x", "x") is True


class TestAssertStepUsesResultFromPrimitiveProduced:
    def test_int_produced_directly(self):
        """Direct int produced value flows to consumer."""
        result = ExecutionResult(steps=[
            # tool_result is a primitive int
            Step(index=0, source="llm", tool_results=[42]),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("x", {"id": 42}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_none_produced_ignored(self):
        """None produced values don't cause false positives."""
        # None tool_call.result is skipped by _produced_values, so this
        # tests the primitive-path candidates construction.
        from agentverify.errors import StepDependencyError

        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=[None]),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("x", {"v": "nothing relevant"}),
            ]),
        ])
        with pytest.raises(StepDependencyError):
            assert_step_uses_result_from(result, step=1, depends_on=0)

# ---------------------------------------------------------------------------
# Numeric-string dataflow (added in v0.3.x for the LangGraph multi-agent
# supervisor example, where tool results arrive as strings like "231317.0"
# but downstream steps consume them as ints.)
# ---------------------------------------------------------------------------


class TestAssertStepUsesResultFromNumericString:
    def test_numeric_string_result_matches_int_consumed(self):
        """A tool result serialized as ``"231317.0"`` should match when the next step consumes ``231317`` as an int.
        """
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=["231317.0"]),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("add", {"a": 231317, "b": 1551000}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_numeric_string_result_matches_float_consumed(self):
        """``"231317.0"`` also matches a float-encoded downstream arg."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=["231317.0"]),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("add", {"a": 231317.0, "b": 1551000.0}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_numeric_string_does_not_match_substring_of_larger_number(self):
        """A ``"231"`` produced value must not falsely match ``1231``."""
        from agentverify.errors import StepDependencyError

        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=["231"]),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("x", {"v": 1231}),
            ]),
        ])
        with pytest.raises(StepDependencyError):
            assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_non_numeric_string_unchanged(self):
        """Non-numeric strings follow the regular substring-match path."""
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=["hello world"]),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("echo", {"msg": "hello world, friend"}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_numeric_string_in_plain_string_consumed(self):
        """Numeric string produced matches the same numeric value appearing inside a plain string consumed argument.
        """
        result = ExecutionResult(steps=[
            Step(index=0, source="llm", tool_results=["231317.0"]),
            Step(index=1, source="llm", tool_calls=[
                ToolCall("log", {"msg": "sum so far: 231317"}),
            ]),
        ])
        assert_step_uses_result_from(result, step=1, depends_on=0)

    def test_numeric_variants_helper_negative(self):
        """``_numeric_string_variants`` returns [] for non-numeric input."""
        from agentverify.assertions import _numeric_string_variants

        assert _numeric_string_variants("hello") == []
        assert _numeric_string_variants("") == []
        assert _numeric_string_variants("12.3.4") == []

    def test_numeric_variants_helper_negative_numbers(self):
        """Negative numbers are recognized as numeric literals."""
        from agentverify.assertions import _numeric_string_variants

        assert _numeric_string_variants("-42") == ["-42"]
        assert _numeric_string_variants("-42.0") == ["-42.0", "-42"]

    def test_numeric_variants_helper_non_integer_float(self):
        """Non-integer floats only keep their original representation."""
        from agentverify.assertions import _numeric_string_variants

        assert _numeric_string_variants("3.14") == ["3.14"]

    def test_contains_number_rejects_empty_needle(self):
        """``_contains_number`` handles the empty needle safely."""
        from agentverify.assertions import _contains_number

        assert _contains_number("123", "") is False

    def test_contains_number_respects_decimal_boundary(self):
        """``231317`` must not match the middle of ``1231317.9``."""
        from agentverify.assertions import _contains_number

        assert _contains_number("1231317.9", "231317") is False
        assert _contains_number("sum 231317, next", "231317") is True


# ---------------------------------------------------------------------------
# Tool result assertions (tool invocation outcome)
# ---------------------------------------------------------------------------

from agentverify.assertions import (
    assert_no_tool_errors,
    assert_retry_count,
    assert_tool_invocation_succeeded,
    assert_tool_result_matches,
)
from agentverify.errors import (
    RetryBudgetError,
    ToolInvocationError,
    ToolResultMatchError,
)
from agentverify.models import Step


def _step(index, tool, results, meta, *, name=None, source="llm"):
    """Build a Step with aligned tool_calls/results/meta for tool result tests."""
    return Step(
        index=index,
        name=name,
        source=source,
        tool_calls=[ToolCall(name=tool)],
        tool_results=results,
        tool_results_meta=meta,
    )


class TestAssertToolInvocationSucceeded:
    def test_known_success_passes(self):
        r = ExecutionResult(steps=[_step(0, "fetch", ["ok"], [{"is_error": False}])])
        assert_tool_invocation_succeeded(r, step=0)

    def test_known_error_fails(self):
        r = ExecutionResult(steps=[_step(0, "fetch", ["boom"], [{"is_error": True}])])
        with pytest.raises(ToolInvocationError) as exc:
            assert_tool_invocation_succeeded(r, step=0)
        assert exc.value.violations[0]["tool_name"] == "fetch"
        assert exc.value.violations[0]["step_index"] == 0

    def test_unknown_passes(self):
        # meta entry without is_error key → unknown → lenient pass
        r = ExecutionResult(steps=[_step(0, "fetch", ["?"], [{}])])
        assert_tool_invocation_succeeded(r, step=0)

    def test_absent_results_passes(self):
        # terminal tool call with no observed result
        r = ExecutionResult(steps=[Step(index=0, tool_calls=[ToolCall("fetch")])])
        assert_tool_invocation_succeeded(r, step=0)

    def test_no_meta_passes(self):
        r = ExecutionResult(steps=[Step(index=0, tool_calls=[ToolCall("fetch")], tool_results=["x"])])
        assert_tool_invocation_succeeded(r, step=0)

    def test_resolve_by_name(self):
        r = ExecutionResult(steps=[_step(0, "fetch", ["boom"], [{"is_error": True}], name="call", source="probe")])
        with pytest.raises(ToolInvocationError):
            assert_tool_invocation_succeeded(r, name="call")

    def test_requires_step_xor_name(self):
        r = ExecutionResult(steps=[_step(0, "fetch", ["ok"], [{"is_error": False}])])
        with pytest.raises(ValueError):
            assert_tool_invocation_succeeded(r)
        with pytest.raises(ValueError):
            assert_tool_invocation_succeeded(r, step=0, name="x")


class TestAssertNoToolErrors:
    def test_all_success_passes(self):
        r = ExecutionResult(steps=[
            _step(0, "a", ["ok"], [{"is_error": False}]),
            _step(1, "b", ["ok"], [{"is_error": False}]),
        ])
        assert_no_tool_errors(r)

    def test_unknown_passes(self):
        r = ExecutionResult(steps=[_step(0, "a", ["?"], [{}])])
        assert_no_tool_errors(r)

    def test_any_error_fails_and_reports_all(self):
        r = ExecutionResult(steps=[
            _step(0, "a", ["ok"], [{"is_error": False}]),
            _step(1, "b", ["boom"], [{"is_error": True}]),
            _step(2, "c", ["bad"], [{"is_error": True}]),
        ])
        with pytest.raises(ToolInvocationError) as exc:
            assert_no_tool_errors(r)
        assert len(exc.value.violations) == 2

    def test_empty_result_passes(self):
        assert_no_tool_errors(ExecutionResult())


class TestAssertToolResultMatches:
    def test_contains_passes(self):
        r = ExecutionResult(steps=[_step(0, "f", ['{"temp": 22}'], [{}])])
        assert_tool_result_matches(r, step=0, contains="temp")

    def test_matches_regex_passes(self):
        r = ExecutionResult(steps=[_step(0, "f", ['{"temp": 22}'], [{}])])
        assert_tool_result_matches(r, step=0, matches=r'"temp":\s*22')

    def test_non_string_result_json_encoded(self):
        r = ExecutionResult(steps=[_step(0, "f", [{"temp": 22}], [{}])])
        assert_tool_result_matches(r, step=0, contains="temp")

    def test_no_match_fails(self):
        r = ExecutionResult(steps=[_step(0, "f", ["sunny"], [{}])])
        with pytest.raises(ToolResultMatchError):
            assert_tool_result_matches(r, step=0, contains="rain")

    def test_no_regex_match_fails(self):
        r = ExecutionResult(steps=[_step(0, "f", ["sunny"], [{}])])
        with pytest.raises(ToolResultMatchError):
            assert_tool_result_matches(r, step=0, matches=r"\d{3}")

    def test_no_results_fails(self):
        r = ExecutionResult(steps=[Step(index=0, tool_calls=[ToolCall("f")])])
        with pytest.raises(ToolResultMatchError):
            assert_tool_result_matches(r, step=0, contains="x")

    def test_requires_exactly_one_mode(self):
        r = ExecutionResult(steps=[_step(0, "f", ["x"], [{}])])
        with pytest.raises(ValueError):
            assert_tool_result_matches(r, step=0)
        with pytest.raises(ValueError):
            assert_tool_result_matches(r, step=0, contains="a", matches="b")

    def test_match_in_named_step(self):
        r = ExecutionResult(steps=[_step(0, "f", ["sunny"], [{}], name="weather", source="probe")])
        with pytest.raises(ToolResultMatchError) as exc:
            assert_tool_result_matches(r, name="weather", contains="rain")
        assert "weather" in str(exc.value)

    def test_contains_list_in_one_result_passes(self):
        r = ExecutionResult(steps=[_step(0, "f", ['{"temp": 22, "unit": "C"}'], [{}])])
        assert_tool_result_matches(r, step=0, contains=["temp", "unit"])

    def test_contains_list_must_appear_in_the_same_result(self):
        r = ExecutionResult(steps=[
            Step(index=0, tool_calls=[ToolCall("f"), ToolCall("g")], tool_results=["temp", "unit"]),
        ])
        with pytest.raises(ToolResultMatchError, match=r"Expected:  \['temp', 'unit'\]"):
            assert_tool_result_matches(r, step=0, contains=["temp", "unit"])

    def test_contains_list_passes_when_a_later_result_has_all(self):
        r = ExecutionResult(steps=[
            Step(index=0, tool_calls=[ToolCall("f"), ToolCall("g")], tool_results=["temp", "TEMP UNIT"]),
        ])
        assert_tool_result_matches(r, step=0, contains=["temp", "unit"], case_sensitive=False)

    def test_contains_list_names_missing_when_all_results_miss_the_same(self):
        r = ExecutionResult(steps=[
            Step(index=0, tool_calls=[ToolCall("f"), ToolCall("g")], tool_results=["temp", "temp"]),
        ])
        with pytest.raises(ToolResultMatchError, match=r"Missing:   \['unit'\]"):
            assert_tool_result_matches(r, step=0, contains=["temp", "unit"])

    def test_contains_list_single_result_names_missing(self):
        r = ExecutionResult(steps=[_step(0, "f", ["temp"], [{}])])
        with pytest.raises(ToolResultMatchError, match=r"Missing:   \['unit'\]"):
            assert_tool_result_matches(r, step=0, contains=["temp", "unit"])

    def test_contains_case_insensitive(self):
        r = ExecutionResult(steps=[_step(0, "f", ['{"City": "TOKYO"}'], [{}])])
        assert_tool_result_matches(r, step=0, contains="tokyo", case_sensitive=False)
        with pytest.raises(ToolResultMatchError, match=r"substring \(case-insensitive\)"):
            assert_tool_result_matches(r, step=0, contains="osaka", case_sensitive=False)

    def test_contains_empty_list_raises_value_error(self):
        r = ExecutionResult(steps=[_step(0, "f", ["x"], [{}])])
        with pytest.raises(ValueError, match="assert_tool_result_matches contains= must not be empty"):
            assert_tool_result_matches(r, step=0, contains=[])


class TestAssertRetryCount:
    def test_within_budget_passes(self):
        r = ExecutionResult(tool_calls=[ToolCall("http"), ToolCall("http"), ToolCall("done")])
        assert_retry_count(r, tool_name="http", max_retries=1)

    def test_exceeds_budget_fails(self):
        r = ExecutionResult(tool_calls=[ToolCall("http"), ToolCall("http"), ToolCall("http")])
        with pytest.raises(RetryBudgetError) as exc:
            assert_retry_count(r, tool_name="http", max_retries=1)
        assert exc.value.observed == 2
        assert exc.value.limit == 1

    def test_non_consecutive_runs_take_max(self):
        # runs: [http,http] (1 retry), [http,http,http] (2 retries) → max 2
        r = ExecutionResult(tool_calls=[
            ToolCall("http"), ToolCall("http"), ToolCall("other"),
            ToolCall("http"), ToolCall("http"), ToolCall("http"),
        ])
        assert_retry_count(r, tool_name="http", max_retries=2)
        with pytest.raises(RetryBudgetError):
            assert_retry_count(r, tool_name="http", max_retries=1)

    def test_zero_retries_passes(self):
        r = ExecutionResult(tool_calls=[ToolCall("http"), ToolCall("other")])
        assert_retry_count(r, tool_name="http", max_retries=0)

    def test_negative_max_rejected(self):
        r = ExecutionResult(tool_calls=[ToolCall("http")])
        with pytest.raises(ValueError):
            assert_retry_count(r, tool_name="http", max_retries=-1)

    def test_bool_max_rejected(self):
        r = ExecutionResult(tool_calls=[ToolCall("http")])
        with pytest.raises(ValueError):
            assert_retry_count(r, tool_name="http", max_retries=True)

    def test_tool_not_called_passes(self):
        r = ExecutionResult(tool_calls=[ToolCall("other")])
        assert_retry_count(r, tool_name="http", max_retries=0)


class TestToolNameResolution:
    def test_multiple_calls_unknown_name_uses_placeholder(self):
        # two tool calls, one result flagged error; result_index 0 maps to call 0
        step = Step(
            index=0,
            tool_calls=[ToolCall("a"), ToolCall("b")],
            tool_results=["x", "boom"],
            tool_results_meta=[{"is_error": False}, {"is_error": True}],
        )
        r = ExecutionResult(steps=[step])
        with pytest.raises(ToolInvocationError) as exc:
            assert_no_tool_errors(r)
        assert exc.value.violations[0]["tool_name"] == "b"

    def test_more_results_than_calls_uses_unknown_label(self):
        step = Step(
            index=0,
            tool_calls=[ToolCall("a"), ToolCall("b")],
            tool_results=["x", "y", "boom"],
            tool_results_meta=[{"is_error": False}, {"is_error": False}, {"is_error": True}],
        )
        r = ExecutionResult(steps=[step])
        with pytest.raises(ToolInvocationError) as exc:
            assert_no_tool_errors(r)
        assert exc.value.violations[0]["tool_name"] == "<unknown>"

    def test_single_call_many_results_maps_to_that_call(self):
        step = Step(
            index=0,
            tool_calls=[ToolCall("only")],
            tool_results=["x", "boom"],
            tool_results_meta=[{"is_error": False}, {"is_error": True}],
        )
        r = ExecutionResult(steps=[step])
        with pytest.raises(ToolInvocationError) as exc:
            assert_no_tool_errors(r)
        assert exc.value.violations[0]["tool_name"] == "only"


# ---------------------------------------------------------------------------
# Integration: framework adapter output -> tool result assertions
# ---------------------------------------------------------------------------


class TestToolResultAssertionsIntegration:
    """End-to-end: an adapter populates the signal, an assertion reads it."""

    def test_langgraph_error_flows_to_no_tool_errors(self):
        from types import SimpleNamespace

        from agentverify.frameworks.langgraph import from_langgraph

        result = from_langgraph({
            "messages": [
                SimpleNamespace(type="ai", content="", tool_calls=[
                    {"name": "fetch", "args": {}, "id": "1"}], usage_metadata=None),
                SimpleNamespace(type="tool", content="503", name="fetch", status="error"),
                SimpleNamespace(type="ai", content="failed", tool_calls=[], usage_metadata=None),
            ]
        })
        with pytest.raises(ToolInvocationError):
            assert_no_tool_errors(result)

    def test_langgraph_success_passes(self):
        from types import SimpleNamespace

        from agentverify.frameworks.langgraph import from_langgraph

        result = from_langgraph({
            "messages": [
                SimpleNamespace(type="ai", content="", tool_calls=[
                    {"name": "fetch", "args": {}, "id": "1"}], usage_metadata=None),
                SimpleNamespace(type="tool", content="ok", name="fetch", status="success"),
                SimpleNamespace(type="ai", content="done", tool_calls=[], usage_metadata=None),
            ]
        })
        assert_no_tool_errors(result)
        assert_tool_invocation_succeeded(result, step=0)

    def test_strands_error_flows_to_per_step(self):
        from types import SimpleNamespace

        from agentverify.frameworks.strands import from_strands

        state = SimpleNamespace(messages=[
            {"role": "assistant", "content": [{"toolUse": {"name": "fetch", "input": {}}}]},
            {"role": "user", "content": [{"toolResult": {"status": "error", "content": [{"text": "boom"}]}}]},
        ])
        result = from_strands(SimpleNamespace(state=state))
        with pytest.raises(ToolInvocationError):
            assert_tool_invocation_succeeded(result, step=0)


def test_assert_retry_count_old_max_name_still_works_with_a_warning():
    import warnings

    from agentverify import ExecutionResult, ToolCall, assert_retry_count

    r = ExecutionResult.from_flat_tool_calls([ToolCall("http"), ToolCall("http")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert_retry_count(r, tool_name="http", max=1)
    [warning] = caught
    assert warning.category is DeprecationWarning and "max_retries=" in str(warning.message)
    assert warning.filename == __file__  # points at the caller
    with pytest.raises(TypeError, match="both max_retries and max"):
        with pytest.warns(DeprecationWarning):
            assert_retry_count(r, "http", 1, max=1)
    with pytest.raises(TypeError, match="unexpected keyword argument 'limit'"):
        assert_retry_count(r, "http", limit=1)
    with pytest.raises(TypeError, match="missing required argument: 'max_retries'"):
        assert_retry_count(r, "http")
