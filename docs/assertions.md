# Assertions

Every assertion agentverify has, with examples. They take an `ExecutionResult` ([how to build one](frameworks.md#build-an-executionresult)). The README's [Quick Start](../README.md#quick-start) shows them at work.

## Assertion Modes

```python
from agentverify import assert_tool_calls, OrderMode, ToolCall, ANY, MATCHES

# Exact match: same tools, same order, same count (default)
assert_tool_calls(result, expected=[...])

# Subsequence: these tools appeared in this order (other calls in between are OK)
assert_tool_calls(result, expected=[...], order=OrderMode.IN_ORDER)

# Set membership: these tools were called (order doesn't matter)
assert_tool_calls(result, expected=[...], order=OrderMode.ANY_ORDER)

# Partial args: only check the keys you care about
assert_tool_calls(result, expected=[
    ToolCall("search", {"query": "Tokyo"}),
], partial_args=True)

# ANY wildcard: ignore a specific argument value
assert_tool_calls(result, expected=[
    ToolCall("get_weather", {"lat": ANY, "lon": ANY}),
])

# MATCHES regex (re.search; anchor with ^/$ for a full match)
assert_tool_calls(result, expected=[
    ToolCall("send_email", {"to": MATCHES(r"^[\w.+-]+@example\.com$")}),
])
```

Collect all failures at once instead of stopping at the first:

```python
from agentverify import assert_all
assert_all(
    result,
    lambda r: assert_tool_calls(r, expected=[...]),
    lambda r: assert_cost(r, max_tokens=1000),
    lambda r: assert_latency(r, max_ms=3000),
    lambda r: assert_no_tool_call(r, forbidden_tools=["delete_user"]),
    lambda r: assert_final_output(r, contains="Tokyo"),
)
```

### Allowed Tools

`assert_no_tool_call` names the tools that must not be called. `assert_tool_calls_allowed` names the ones that may, with conditions on their arguments, and fails on every other call:

```python
from agentverify import assert_tool_calls_allowed

assert_tool_calls_allowed(result, allowed={
    "get_weather": {
        "type": "object",
        "properties": {"city": {"type": "string", "maxLength": 40}, "days": {"type": "integer", "minimum": 1, "maximum": 7}},
        "required": ["city"],
        "additionalProperties": False,
    },
    "say_hello": None,  # any arguments
})
```

![An MCP agent's tool calls outside the allow list: a list_issues call with state 'all', and a get_issue call on another repository](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/safety.png)

The conditions are the part of JSON Schema that tool parameter schemas use (`type`, `enum`, `minimum`, `maxLength`, `pattern`, `required`, `properties`, `additionalProperties`, ...), compared strictly; an unknown keyword raises `ValueError` ([rules](reference.md#assert_tool_calls_allowed-conditions)). A failure (`ToolPolicyError`) lists each call outside the policy with its position and reasons.

### Budgets and Final Output

`token_usage` is filled in by the `cassette` fixture, `MockLLM`, every adapter, and `from_otel`; `duration_ms` by the `cassette` fixture, `MockLLM`, and `from_otel`. A cassette fills `total_cost_usd` too, from LiteLLM's price table or a prices file of your own, when it records or runs live, and on replays when a prices setting is given ([prices](live-runs.md#cost-per-task)); for other results, set it yourself or use `estimate_cost(result)`. On replay, `result.duration_ms` is the replay's own time (each step keeps its recorded `duration_ms`), so check latency on a recording or a live run.

A count is `None` when it is not known in full: a cassette's or `from_otel`'s `token_usage` is `None` when a call reported no usage, never the sum of the others. Without `strict`, `assert_cost` and `assert_latency` skip a limit whose data is `None`, except that `assert_cost` still fails when the calls that did report usage are over `max_tokens` already; with `strict=True` they fail on it, so `strict=True` checks that the count is complete, not only that it exists. A limit that is not a finite number is a `ValueError`, and a cost or time that is `nan` fails the check.

```python
from agentverify import assert_cost, assert_final_output, assert_latency

assert_cost(result, max_tokens=500, max_cost_usd=0.01)   # either bound is optional
assert_latency(result, max_ms=3000)

assert_final_output(result, contains="Tokyo")             # or equals=..., matches=r"\d+°C"
assert_final_output(result, contains=["Tokyo", "22°C"], case_sensitive=False)
```

`assert_cost` and `assert_latency` pass when their data is missing; `strict=True` requires it. `assert_step_output` and `assert_tool_result_matches` take the same `contains` / `equals` / `matches` options as `assert_final_output`.

## Step-Level Assertions

For agents that make several LLM calls per run (ReAct, Plan-and-Execute, multi-hop retrieval), each call is a step in `result.steps`; `result.tool_calls` is the flat view.

```python
from agentverify import assert_step, assert_step_output, ToolCall, MATCHES

@pytest.mark.agentverify
def test_plan_and_execute(cassette):
    with cassette("trip_planner.yaml", provider="openai") as rec:
        plan_trip("2 nights in Shibuya, Tokyo")
    result = rec.to_execution_result()

    # Step 0: agent plans what to search for
    assert_step_output(result, step=0, contains="flights")

    # Step 1: agent calls the flight search tool
    assert_step(result, step=1, expected_tool=ToolCall("search_flights", {"city": "Tokyo"}))

    # Step 2: agent calls the hotel search with the neighborhood the user asked for
    assert_step(result, step=2, expected_tool=ToolCall("search_hotels", {"area": MATCHES(r"Shibuya")}))
```

### Assert Step-to-Step Data Flow

`assert_step_uses_result_from()` verifies that one step's input references data produced by another. Catches "agent ignored the tool result" bugs.

```python
from agentverify import assert_step_uses_result_from

# Verify step 2 (hotel search) actually uses the result of step 1 (flight search)
assert_step_uses_result_from(result, step=2, depends_on=1)

# Restrict to a specific channel
assert_step_uses_result_from(result, step=2, depends_on=1, via="tool_result")
```

It looks for a value step 1 produced (a tool result or its output) in step 2's input or tool arguments, and works on cassette replay for every provider ([rules and an example](reference.md#assert_step_uses_result_from)).

### Workflow-Style Agents with `step_probe`

Many production agents aren't pure ReAct loops. They mix LLM calls with caching, state management, validation, and conditional branches. `step_probe()` lets you mark logical step boundaries in your agent code so tests can assert on those non-LLM steps.

```python
# agent.py
from agentverify import step_probe

def run_agent(query: str) -> str:
    with step_probe("fetch_cache") as p:
        cached = cache.get(query)
        p.set_tool_result({"hit": cached is not None})
        if cached:
            return cached
    with step_probe("call_llm"):
        response = llm.invoke(query)
    with step_probe("postprocess", output="formatted"):
        return format_output(response)
```

```python
# test_agent.py
def test_cache_miss_path():
    with MockLLM([mock_response(content="42")], provider="openai") as rec:
        run_agent("what's the answer?")
    result = rec.to_execution_result()
    assert_step(result, name="fetch_cache", expected_tools=[])  # probe with no tool calls
    assert_step_output(result, name="call_llm", contains="42")  # the LLM step returned the answer
    assert_step_output(result, name="postprocess", equals="formatted")
```

Outside a cassette or `MockLLM`, `step_probe` does nothing, so it is safe to leave in production code.

## Multi-Agent Handoffs

In a multi-agent run, assert which agent handed control to which, and which agent acted at a step.

```python
from agentverify import ANY, Handoff, ToolCall, assert_handoffs, assert_no_handoff, assert_step

assert_handoffs(result, expected=[
    Handoff("supervisor", "research_expert"),
    Handoff("research_expert", "supervisor"),
    Handoff("supervisor", "math_expert"),
])  # order=OrderMode.EXACT (default), IN_ORDER, or ANY_ORDER

assert_no_handoff(result, to_agent="admin_expert")

assert_step(result, step=1, agent="research_expert", expected_tool=ToolCall("web_search", ANY))
```

`result.handoffs` lists them, and `Step.agent` names the agent at each step. The framework adapters and `from_otel` take the names from the framework; a cassette reads them from the handoff tool calls (`transfer_to_<agent>`, ADK's `transfer_to_agent`), so the first agent is unnamed: `Handoff(ANY, "research_expert")`. How each is read, and how names compare, is in [docs/handoffs.md](handoffs.md).

## Tool Result Assertions

Knowing the agent *called* the right tool is not the same as knowing the call *worked*. A tool can return a 5xx, time out, or hand back an empty body, and the LLM will often smooth that over in its final reply. These assertions check the result a tool handed back:

```python
from agentverify import (
    assert_tool_invocation_succeeded,
    assert_no_tool_errors,
    assert_tool_result_matches,
    assert_retry_count,
)

# Affirmative: the tool call(s) at this step returned a usable result
assert_tool_invocation_succeeded(result, step=1)

# Blanket safety net: no tool anywhere in the run errored
assert_no_tool_errors(result)

# The tool returned a well-shaped / non-empty result
assert_tool_result_matches(result, step=1, contains="temperature")
assert_tool_result_matches(result, step=1, matches=r'"temp":\s*\d+')
# Every substring must appear in the same tool result; case_sensitive=False ignores case
assert_tool_result_matches(result, step=1, contains=["temp", "unit"], case_sensitive=False)

# Budget on retries of a flaky tool (counted from consecutive repeat calls)
assert_retry_count(result, tool_name="http_request", max_retries=2)
```

The adapters and cassette replay read each framework's own tool-error convention, and a result is a known error, a known success, or unknown; the assertions fail only on a known error, so a test gives the same verdict live and on replay ([details](tool-results.md)). `assert_no_tool_errors` is a blanket gate: if the agent is meant to recover from a failure (a 429 then a retry), assert the steps that must succeed with `assert_tool_invocation_succeeded(step=N)` instead.

## Checking What the Model Was Sent

`iter_request_texts` walks every text the agent sent the model, with where it sits: the system prompt, each message with its role, tool call arguments and tool results with the tool's name, the tool definitions (including `enum` values), and the provider's other parameters, in every provider's shape. Use it for checks of your own (personal data, internal ids):

```python
from agentverify import assert_no_credential_urls, iter_request_texts

for where, text in iter_request_texts("tests/cassettes/weather_agent.yaml"):
    # where: request[1].message[3](tool).tool_result[0](get_weather).temp, ...
    assert not EMPLOYEE_ID.search(text), where

# Fails on a presigned link a tool returned, ?access_token=, X-Amz-Signature, a JWT, ...
assert_no_credential_urls("tests/cassettes/camera_history.yaml")
```

`assert_no_credential_urls` names where each URL was and its host, never the value. It also takes a recorder after the run; `extra_patterns` and `ignore` adjust what counts ([details](cassettes.md#checking-what-the-model-was-sent)).

## Production Traces

`from_otel` turns OpenTelemetry traces of agent runs into `ExecutionResult`s, one per trace, so the same assertions run on what the agent did in production or on staging, without a judge model:

```python
from agentverify import assert_no_tool_call, assert_no_tool_errors
from agentverify.traces import from_otel

for result in from_otel("traces.jsonl"):  # an OTLP JSON export
    assert_no_tool_call(result, forbidden_tools=["delete_user"])
    assert_no_tool_errors(result)
```

It reads an OTLP JSON export or the OpenTelemetry SDK's spans, and is tested with the traces of Strands Agents, Pydantic AI, Google ADK, and the OpenAI Agents SDK (through OpenInference and OpenLLMetry). Arguments, results, and text are there only when the instrumentation captures message content ([details](reference.md#production-traces-from_otel)).

## Error Messages

Clear, structured output when assertions fail:

```
ToolCallSequenceError: Tool call sequence mismatch at index 1 (step 0)

Expected:
  [0] get_location(city="Tokyo")
  [1] get_news(topic="weather")     ← first mismatch

Actual:
  [0] get_location(city="Tokyo")
  [1] search_web(query="Tokyo weather")  ← actual
```

Every error, the cassette ones included, extends `AgentVerifyError`, which extends `AssertionError`, so pytest reports it as a test failure. The [API reference](reference.md#errors) lists them with what raises each.
