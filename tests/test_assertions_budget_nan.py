"""assert_cost and assert_latency: a limit that is not a finite number is an error, and a nan measurement fails."""

import math

import pytest

from agentverify import CostBudgetError, ExecutionResult, LatencyBudgetError, assert_cost, assert_latency


def _result(**values):
    return ExecutionResult.from_dict({"tool_calls": [], "token_usage": {"input_tokens": 10, "output_tokens": 1}, **values})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "1"])
def test_a_limit_must_be_a_finite_number(bad):
    with pytest.raises(ValueError, match="max_cost_usd must be a finite number"):
        assert_cost(_result(total_cost_usd=0.1), max_cost_usd=bad)
    with pytest.raises(ValueError, match="max_tokens must be a finite number"):
        assert_cost(_result(), max_tokens=bad)
    with pytest.raises(ValueError, match="max_ms must be a finite number"):
        assert_latency(_result(duration_ms=5.0), max_ms=bad)


def test_a_nan_measurement_fails():
    with pytest.raises(CostBudgetError, match="total_cost_usd is nan"):
        assert_cost(_result(total_cost_usd=math.nan), max_cost_usd=1.0)
    with pytest.raises(LatencyBudgetError, match="duration_ms is nan"):
        assert_latency(_result(duration_ms=math.nan), max_ms=1000)
    assert_cost(_result(total_cost_usd=0.5), max_cost_usd=1.0, max_tokens=100)
    assert_latency(_result(duration_ms=5.0), max_ms=1000)


def test_a_mock_response_without_tokens_counts_none():
    """mock_response's tokens default to 0: a mock with tokens on some responses keeps their sum, so the budget still fails."""
    from agentverify import MockLLM, mock_response

    with MockLLM([mock_response(tool_calls=[("search", {})]), mock_response("done", input_tokens=900, output_tokens=200)], provider="openai") as llm:
        import openai

        client = openai.OpenAI(api_key="sk-test")
        client.chat.completions.create(model="gpt-x", messages=[{"role": "user", "content": "a"}])
        client.chat.completions.create(model="gpt-x", messages=[{"role": "user", "content": "b"}])
    result = llm.to_execution_result()
    assert result.token_usage is not None and result.token_usage.total_tokens == 1100
    with pytest.raises(CostBudgetError):
        assert_cost(result, max_tokens=500)



def test_real_numbers_of_other_types_are_limits_too():
    from decimal import Decimal
    from fractions import Fraction

    assert_cost(_result(total_cost_usd=0.1), max_cost_usd=Decimal("0.5"), max_tokens=Fraction(100, 1))
    assert_latency(_result(duration_ms=5.0), max_ms=Decimal("500"))
    with pytest.raises(ValueError):
        assert_cost(_result(), max_tokens=Decimal("NaN"))
    with pytest.raises(ValueError):
        assert_latency(_result(duration_ms=5.0), max_ms=Decimal("sNaN"))  # cannot even be made a float


def test_an_incomplete_count_already_over_the_limit_fails():
    """With the total unknown, the calls that reported usage are a lower bound: over the limit already, the check fails."""
    from agentverify import TokenUsage
    from agentverify.models import Step

    result = ExecutionResult(steps=[Step(index=0, model="m", token_usage=TokenUsage(900, 200)), Step(index=1, model="m")])
    assert result.token_usage is None
    with pytest.raises(CostBudgetError, match="at least 1100"):
        assert_cost(result, max_tokens=500)
    assert_cost(result, max_tokens=5000)  # unknown, and not over what is known: skipped without strict
    with pytest.raises(CostBudgetError):
        assert_cost(result, max_tokens=5000, strict=True)



def test_a_measured_value_of_another_number_type_compares_with_any_limit():
    from decimal import Decimal

    with pytest.raises(CostBudgetError):
        assert_cost(_result(total_cost_usd=Decimal("0.02")), max_cost_usd=Decimal("0.01"))
    with pytest.raises(LatencyBudgetError):
        assert_latency(_result(duration_ms=Decimal("600")), max_ms=Decimal("500.5"))
    with pytest.raises(CostBudgetError, match="is nan"):
        assert_cost(_result(total_cost_usd=Decimal("NaN")), max_cost_usd=1)
    assert_cost(_result(total_cost_usd=Decimal("0.005")), max_cost_usd=0.01)
