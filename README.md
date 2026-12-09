# agentverify

[![PyPI](https://img.shields.io/pypi/v/agentverify)](https://pypi.org/project/agentverify/)
[![Downloads](https://img.shields.io/pepy/dt/agentverify)](https://pepy.tech/projects/agentverify)
[![CI](https://github.com/simukappu/agentverify/actions/workflows/ci.yml/badge.svg)](https://github.com/simukappu/agentverify/actions/workflows/ci.yml)
[![Coverage](https://coveralls.io/repos/github/simukappu/agentverify/badge.svg?branch=main)](https://coveralls.io/github/simukappu/agentverify?branch=main)
[![License](http://img.shields.io/badge/license-MIT-blue.svg?style=flat)](https://github.com/simukappu/agentverify/blob/main/LICENSE)

**Test AI agents deterministically in CI, and measure what a green replay hides.**

agentverify is a pytest plugin, with a small `agentverify` command, for deterministic testing of AI agent actions. Record real LLM calls and the agent's tool calls once, and replay them in CI with zero cost, or run against a live LLM with flexible matchers that tolerate prompt variation. Either way, assert exactly what your agent did: which tools it called, what data flowed between steps, how much it cost, and whether it stayed within your safety rules.

![agentverify failure output: a supervisor that skipped the research agent, and a math step that ignored the previous step's result](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/multi-agent.png)

Specifically:

- **Tool call sequences**: exact order, subsequence, or set membership, with regex / wildcard argument matching, and an allow list with argument conditions
- **Step-level execution**: each LLM call is a step; assert what tool was called at step N, what the step's output was, and that step N's input references data produced by step M
- **Tool outcomes**: whether each tool call actually returned a usable result (vs. errored, timed out, or came back empty), what the result contained, and how many times a flaky tool was retried
- **Multi-agent routing**: which agent handed off to which, and which agent acted at each step
- **Budgets**: token counts, cost in USD, end-to-end latency
- **What the model was sent**: no credential URLs, and your own checks on every text in the requests
- **Cassettes that stay honest**: replay fails when the prompt or a tool schema changed, or when a cassette is past its age limit
- **Runtime verification**: temporal rules over a run (approval before acting, within ten minutes, once per approval), and the Dogwood policies a gateway enforces, checked against recorded runs
- **Production traces**: the same assertions on OpenTelemetry traces
- **Measuring what replay hides**: pass rates of every assertion over live samples, cassette diffs, faults in tool results, judge calibration, and how often to re-check

Adapters cover LangChain, LangGraph, Strands Agents, OpenAI Agents SDK, Pydantic AI, Google ADK, and CrewAI; a small [custom converter](#custom-converters) plugs in anything else. LLM providers: OpenAI (Chat Completions and Responses), Amazon Bedrock, Google Gemini, Anthropic, and LiteLLM, sync or async, streamed or not. Cassettes are human-readable YAML: commit them to git, review them in PRs, run them in CI without an API key.

## Why I built this

When I started building agents that call tools in a loop, I ran into a failure mode that is easy to introduce and easy to miss: the agent calls the wrong tool, ignores a tool result, or quietly retries a failing call until the budget runs over. I wanted those caught in CI the way any other regression is. But the usual options did not fit. Mocking everything proves nothing, and running against a real LLM is unreliable, costs money, and needs an API key in CI.

What I wanted was boring. Run the agent once, record what it did, and assert on it in CI like any other function: the tool sequence, the arguments, the cost, the steps where one tool's output feeds the next. Review the recording in the PR next to the prompt change that produced it. No judge model, no scoring, no cloud account. The cassette-replay path is what keeps those tests in CI without a key or a bill.

Then the next question: a green replay is one recorded run passing, so what does it say about the live model? The same assertions, run against the live model again and again, measure that, and faults with a known answer measure the judge you add on top. agentverify still has no judge of its own.

This is probably for you if:

- You've shipped an agent that calls tools in a loop and need CI-safe regression tests for it
- You've hit bugs like "it ignored the tool result" or "it called the wrong tool"
- You want prompt and tool changes reviewed in PRs via a concrete diff, not an informal "looks fine locally" signoff
- You're building on MCP servers and need to pin down which tools get called with which arguments
- You want token, cost, and latency budgets enforced in CI, not caught only on the billing dashboard
- You use an LLM judge and want to know how often it misses a broken run

agentverify tests and measures what the agent did. It runs next to a quality-evaluation tool, not instead of one:

- **On every PR: agentverify replay.** Assert tool calls, arguments, step-to-step data flow, handoffs, cost, and latency in pytest. Replay calls no LLM and no tool, needs no secret or cloud account, and runs in seconds. The same assertions also run on [production traces](#production-traces).
- **On a schedule: agentverify live runs.** The same tests against the live model, several runs each, for every assertion's pass rate and the samples to compare ([Live Runs and Measuring](#live-runs-and-measuring)).
- **On staging, on a schedule: a judge-based evaluator** such as Amazon Bedrock AgentCore Evaluations, DeepEval, or LangSmith. Score answer quality and run datasets, where the judge model's cost is worth paying, and check the judge with [`calibrate_judge`](https://github.com/simukappu/agentverify/blob/main/docs/faults.md#calibrating-a-judge).

## Install

```bash
pip install agentverify
```

Requires Python 3.10+ and pytest 7+.

## Quick Start

After [installing](#install), copy this into `test_agent.py` and run `pytest`. No LLM calls, no API keys, no cassettes needed. Just pure assertions on an `ExecutionResult`.

```python
from agentverify import (
    ExecutionResult, ToolCall, ANY,
    assert_tool_calls, assert_cost, assert_no_tool_call, assert_final_output,
)

# Build an ExecutionResult from your agent's output (or a dict)
result = ExecutionResult.from_dict({
    "tool_calls": [
        {"name": "get_location", "arguments": {"city": "Tokyo"}},
        {"name": "get_weather", "arguments": {"lat": 35.6, "lon": 139.7}},
    ],
    "token_usage": {"input_tokens": 50, "output_tokens": 30},
    "total_cost_usd": 0.002,
    "final_output": "The weather in Tokyo is sunny, 22°C.",
})

def test_tool_sequence():
    assert_tool_calls(result, expected=[
        ToolCall("get_location", {"city": "Tokyo"}),
        ToolCall("get_weather", {"lat": ANY, "lon": ANY}),
    ])

def test_budget():
    assert_cost(result, max_tokens=500, max_cost_usd=0.01)

def test_safety():
    assert_no_tool_call(result, forbidden_tools=["delete_user", "drop_table"])

def test_output():
    assert_final_output(result, contains="Tokyo")
```

```
$ pytest test_agent.py -v
test_agent.py::test_tool_sequence PASSED
test_agent.py::test_budget PASSED
test_agent.py::test_safety PASSED
test_agent.py::test_output PASSED
```

> **Using a real agent framework?** See the [Real-World Example](#real-world-example) below, or the [Examples](#examples) table for every runnable sample.

## Real-World Example

### Strands Weather Forecaster — Two-Step ReAct

Test the [Strands Weather Forecaster](https://strandsagents.com/docs/examples/python/weather_forecaster/), an official Strands Agents sample. The agent uses the `http_request` tool to call the National Weather Service API, which returns the forecast URL for the requested location; the agent then calls that URL to get the actual forecast. Two steps, one piece of data flowing between them: the simplest shape of a ReAct loop.

```python
import pytest
from agentverify import (
    assert_tool_calls, assert_cost, assert_latency,
    assert_no_tool_call, assert_final_output, assert_all,
    ToolCall, MATCHES,
)

# Import the weather agent from the Strands sample
# (see https://strandsagents.com/docs/examples/python/weather_forecaster/)
from weather_agent import weather_agent


@pytest.fixture(autouse=True)
def fresh_conversation():
    """The sample's agent is a module-level object that keeps its conversation between calls."""
    weather_agent.messages.clear()


@pytest.mark.agentverify
def test_weather_agent(cassette):
    """Verify tool sequence, budget, latency, safety, and final output in one go."""
    with cassette("weather_seattle.yaml", provider="bedrock") as rec:
        weather_agent("What's the weather in Seattle?")

    result = rec.to_execution_result()
    assert_all(
        result,
        # Two http_request calls with distinct URL shapes: location lookup then forecast
        lambda r: assert_tool_calls(r, expected=[
            ToolCall("http_request", {"method": "GET", "url": MATCHES(r"/points/")}),
            ToolCall("http_request", {"method": "GET", "url": MATCHES(r"/forecast")}),
        ]),
        lambda r: assert_cost(r, max_tokens=15000),
        lambda r: assert_latency(r, max_ms=10_000),
        lambda r: assert_no_tool_call(r, forbidden_tools=["write_file", "execute_command"]),
        lambda r: assert_final_output(r, contains="Seattle"),
    )
```

`MATCHES(pattern)` is a regex matcher. See [Assertion Modes](#assertion-modes) for `ANY`, `MATCHES`, `OrderMode`, and `partial_args`. The example's tests also check each ReAct step and that the second call uses the first one's result ([Step-Level Assertions](#step-level-assertions)). More agents, from an LLM-as-a-judge loop to an ADK agent team, are in the [Examples](#examples).

## Build an ExecutionResult

Every agentverify assertion takes an `ExecutionResult`. You can build one three ways:

1. **From a dict**: convenient for quick tests and fixtures, as in the [Quick Start](#quick-start).
2. **From a built-in adapter**: one-liner for LangChain, LangGraph, Strands Agents, OpenAI Agents SDK, Pydantic AI, Google ADK, and CrewAI. See [Framework Integration](#framework-integration).
3. **From a custom converter**: for frameworks or pure-Python agents not covered by a built-in adapter, map your output to the schema below. See [`examples/custom-converter-python-agent/`](https://github.com/simukappu/agentverify/tree/main/examples/custom-converter-python-agent) for a complete walkthrough with an Anthropic SDK agent, including a pre-recorded cassette and step-level tests.

The keys `from_dict()` takes (`steps`, or a flat `tool_calls` for one step, `token_usage`, `total_cost_usd`, `duration_ms`, `final_output`, `handoffs`) are in the [API reference](https://github.com/simukappu/agentverify/blob/main/docs/reference.md#result-objects); `from_json()`, `to_dict()`, and `to_json()` use the same shape.

## Record & Replay with Cassettes

Record real LLM API calls once, then replay them in CI forever. Zero cost, fully deterministic.

```python
import pytest
from agentverify import assert_tool_calls, ToolCall, ANY

@pytest.mark.agentverify
def test_weather_agent(cassette):
    with cassette("weather_agent.yaml", provider="openai") as rec:
        run_my_agent("What's the weather in Tokyo?")   # your agent, unchanged
    result = rec.to_execution_result()                # after the block
    assert_tool_calls(result, expected=[
        ToolCall("get_location", {"city": "Tokyo"}),
        ToolCall("get_weather", {"lat": ANY, "lon": ANY}),
    ])
```

The `cassette` fixture comes with the plugin. It patches each LLM SDK's call method (not HTTP), so the agent runs as it is.

```bash
# First run: record real LLM calls to cassette file
pytest --cassette-mode=record

# All subsequent runs: replay from cassette (zero cost, deterministic)
pytest
```

Cassettes are YAML (or JSON). There are five modes:

| Mode | Behavior |
|---|---|
| `AUTO` (default) | Replay if the file exists; otherwise call the real API and save nothing |
| `RECORD` | Call the real API and save |
| `REPLAY` | Replay; a missing file is an error |
| `RECORD_MISSING` | Record only the cassettes that do not exist yet, replay the rest, and list the new ones |
| `RECORD_STALE` | Record only the missing, expired, and no-longer-matching cassettes (running those tests again), and list where each changed ([details](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#re-recording-only-the-stale-cassettes)) |

On the command line they are `--cassette-mode=auto`, `record`, `replay`, `record-missing`, and `record-stale`.

### Tool Calls

The cassette records the agent's tool calls too. Replay returns each tool's recorded result instead of running the tool, so a replayed test makes no tool requests, needs no tool credentials, and leaves no side effects:

```yaml
tool_executions:
- name: http_request
  arguments: {method: GET, url: https://api.weather.gov/points/47.6062,-122.3321}
  step: 0
  result: {status: success, content: [{text: ...}]}
```

Tools are recorded through every built-in framework and MCP's `ClientSession.call_tool`; for a hand-written agent, decorate the tool function with `@cassette_tool`. Calls match on the tool name and arguments; a call with no recording raises `CassetteToolMismatchError`. Replay does not restore what a tool changed in the process (Google ADK `tool_context.state`, Pydantic AI `deps`), so pass `replay_tools=False` when a test depends on that or on a tool's side effects. Which calls still run for real, and the other details, are in [docs/cassettes.md](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#tool-replay).

### Stale Cassette Detection

Replay checks that the agent still sends what was recorded: the model, the tool names and schemas, the system prompt, and the user's text ([details](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#request-matching)). A change raises `CassetteRequestMismatchError` with a diff, even if the agent's framework caught it, and pytest lists the stale cassettes and the command that re-records them:

![A one-line system prompt change failing replay with a diff, and the stale cassettes summary with the command that re-records them](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/stale-cassette.png)

Text that changes on every run, such as today's date in a prompt, can be left out with `match_ignore`, a list of regular expressions. `match_requests=False` (or `--no-cassette-match-requests`) turns matching off.

```python
with cassette("my_test.yaml", provider="openai", match_ignore=[r"\d{4}-\d{2}-\d{2}"]) as rec:
    run_my_agent("What's the weather?")
```

Matching leaves tool results alone, since a tool that runs for real may return something new. To also notice changed tool results, message roles, or parameters, turn on [drift](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#drift): `agentverify_cassette_drift = "warn"` in the pytest settings, or `cassette(drift="fail")` for the cassettes that matter most. It raises `CassetteDriftError` or lists the places that differ, never the values.

### Keeping Cassettes Current

- Re-record a cassette in the same PR as the prompt or tool change that made it stale
- Pin model versions (a dated snapshot, not a moving alias) so cassettes don't silently shift underneath you
- Treat cassette diffs as part of the PR review. A YAML diff next to the prompt diff is a feature, not noise
- Use `MATCHES` and `partial_args=True` to assert on the stable parts of tool arguments
- Set an expiry, so that cassettes nobody re-records fail instead of drifting away from the live model unnoticed:

```toml
# pyproject.toml
[tool.pytest.ini_options]
agentverify_cassette_max_age = "30d"   # replaying an older cassette raises CassetteExpiredError
```

```bash
pytest --cassette-max-age=7d         # this run only; cassette(max_age=...) sets one cassette
pytest --cassette-expired=warn       # warn instead of failing, when there is no time to re-record
pytest --cassette-report             # list the cassettes: recorded when, with which model, expired or not
pytest --cassette-mode=record-stale  # re-record only what is stale, and list what changed
```

The rules for ages, the report, and the calls cassettes cannot record are in [docs/cassettes.md](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md).

### Async Agents

The cassette is a plain context manager, so it works around `await` calls too. Async clients of every provider are recorded, and calls that overlap (`asyncio.gather`, threads) replay with their own responses ([example](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#async-and-concurrent-calls)).

### Cassette Sanitization

Recordings are sanitized before they are saved: API keys and tokens of the common providers, Bearer tokens, and call arguments and headers under credential keys (`api_key`, `authorization`, `cookie`, ...) are redacted. Add patterns of your own with `sanitize=[*DEFAULT_PATTERNS, SanitizePattern(...)]` ([details](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#sanitization)).

## Live Runs and Measuring

A replay that passes says one recorded run passed. A live model does not take the same path every time: a supervisor may route to the wrong agent one run in ten. The same tests measure that, run against the live model:

```python
@pytest.mark.agentverify(runs=10, min_pass_rate=0.9)
def test_routes_billing_questions(cassette):
    with cassette("billing.yaml", provider="openai") as rec:
        run_supervisor("Why was I charged twice?")
    assert_handoffs(rec.to_execution_result(), expected=[Handoff(ANY, "billing")], order=OrderMode.IN_ORDER)
```

```bash
pytest                      # replays the cassette once, as usual
pytest --agentverify-live   # runs it 10 times against the live model; fails below 90%
pytest --agentverify-live --agentverify-runs=10 --agentverify-max-calls=2000 \
       --agentverify-samples=samples/week1 --agentverify-results=samples/week1.jsonl   # the whole suite, sampled
```

Under `--agentverify-live`, each cassette calls the real model and tools and never writes over the recording. Each run is a full run of the test, fixtures included. `--agentverify-runs` gives every test that uses `cassette` that many runs, and agentverify's assertions record their outcome instead of stopping the test, so each one gets its own pass rate (label them with `tag=`). `--agentverify-samples` keeps each run's cassettes, `--agentverify-results` writes the runs and pass rates (with Wilson intervals and pass@k) as JSON Lines, and `--agentverify-max-calls` / `--agentverify-max-tokens` cap the cost ([docs](https://github.com/simukappu/agentverify/blob/main/docs/live-runs.md)).

![Ten live runs of a home agent: the tool-call assertions pass every time, the wording of the alert fails three times in ten, and agentverify power shows how long each re-check schedule takes to notice](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/live-runs.png)

Then, from what was measured:

- **Diffs**: `agentverify diff recording.yaml sample.yaml` lists where two cassettes differ, never the values ([docs](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#comparing-cassettes)).
- **Schedules**: `agentverify power` turns the failure rates into how long a re-check schedule takes to find each failure ([docs](https://github.com/simukappu/agentverify/blob/main/docs/live-runs.md#how-often-to-check)).
- **Faults and judges**: `mutate_cassette` changes tool results by fixed rules (a stale value, swapped owners, an error shown as success), so you know which runs are broken, and `calibrate_judge` measures your judge on them: false flags, recall, and agreement with people ([docs](https://github.com/simukappu/agentverify/blob/main/docs/faults.md)).

```python
from agentverify import JudgePair, ToolResultMutation, calibrate_judge, mutate_cassette
from agentverify.faults import set_field

mutate_cassette("tests/cassettes/door.yaml", "faults/door.stale.yaml",
                [ToolResultMutation("stale-lock-state", "get_lock_state", set_field("locked", True))])
# Replay both cassettes, give your judge each run, and see how often it notices
report = calibrate_judge([JudgePair(original=run, mutated=broken, kind="stale-lock-state")], my_judge)
```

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

The conditions are the part of JSON Schema that tool parameter schemas use (`type`, `enum`, `minimum`, `maxLength`, `pattern`, `required`, `properties`, `additionalProperties`, ...), compared strictly; an unknown keyword raises `ValueError` ([rules](https://github.com/simukappu/agentverify/blob/main/docs/reference.md#assert_tool_calls_allowed-conditions)). A failure (`ToolPolicyError`) lists each call outside the policy with its position and reasons.

### Budgets and Final Output

`token_usage` and `duration_ms` are filled in by the `cassette` fixture, `MockLLM`, and every adapter; `total_cost_usd` is yours to set, since a pricing table would go stale. Replay measures replay time, so check latency on a recording or a live run.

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

It looks for a value step 1 produced (a tool result or its output) in step 2's input or tool arguments, and works on cassette replay for every provider ([rules and an example](https://github.com/simukappu/agentverify/blob/main/docs/reference.md#assert_step_uses_result_from)).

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

`result.handoffs` lists them, and `Step.agent` names the agent at each step. The framework adapters and `from_otel` take the names from the framework; a cassette reads them from the handoff tool calls (`transfer_to_<agent>`, ADK's `transfer_to_agent`), so the first agent is unnamed: `Handoff(ANY, "research_expert")`. How each is read, and how names compare, is in [docs/handoffs.md](https://github.com/simukappu/agentverify/blob/main/docs/handoffs.md).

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

The adapters and cassette replay read each framework's own tool-error convention, and a result is a known error, a known success, or unknown; the assertions fail only on a known error, so a test gives the same verdict live and on replay ([details](https://github.com/simukappu/agentverify/blob/main/docs/tool-results.md)). `assert_no_tool_errors` is a blanket gate: if the agent is meant to recover from a failure (a 429 then a retry), assert the steps that must succeed with `assert_tool_invocation_succeeded(step=N)` instead.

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

`assert_no_credential_urls` names where each URL was and its host, never the value. It also takes a recorder after the run; `extra_patterns` and `ignore` adjust what counts ([details](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#checking-what-the-model-was-sent)).

## Runtime Verification

Some rules are about a whole run: a lock only after the owner approved it, within ten minutes, once per approval, and read back afterwards. `assert_trajectory` checks temporal rules like these against a trace: a cassette's run, or a log of your own, such as a tool gateway's records with the approvals a person gave outside the model's conversation.

```python
from datetime import timedelta
from agentverify import assert_trajectory, assert_tool_calls_authorized, from_events
from agentverify.temporal import after, before, call, event, never, once_per

trace = from_events("gateway.jsonl")   # or an ExecutionResult
assert_trajectory(
    trace,
    before(event("confirmation", approved=True), call("door.lock"), same={"confirmationId": "confirmation_id"}, within=timedelta(minutes=10)),
    once_per(call("door.lock"), key="confirmation_id"),
    after(call("door.lock"), call("door.read_lock")),
    never(call("door.unlock")),
)

# The Dogwood (or Cedar) policies the gateway enforces, decided call by call (pip install "agentverify[dogwood]")
assert_tool_calls_authorized(trace, policies="policies/home.dw", action_schema="policies/home.cedarschema", calls=call(decision="allowed"))
```

This is runtime verification, a lightweight formal method: the rules have a precise meaning, and each check is deterministic, but it covers the runs you observe, not every possible run (that would take formal verification, a proof). The trace format, the rules, Dogwood, and related work are in [docs/runtime-verification.md](https://github.com/simukappu/agentverify/blob/main/docs/runtime-verification.md).

## Production Traces

`from_otel` turns OpenTelemetry traces of agent runs into `ExecutionResult`s, one per trace, so the same assertions run on what the agent did in production or on staging, without a judge model:

```python
from agentverify import assert_no_tool_call, assert_no_tool_errors
from agentverify.traces import from_otel

for result in from_otel("traces.jsonl"):  # an OTLP JSON export
    assert_no_tool_call(result, forbidden_tools=["delete_user"])
    assert_no_tool_errors(result)
```

It reads an OTLP JSON export or the OpenTelemetry SDK's spans, and is tested with the traces of Strands Agents, Pydantic AI, Google ADK, and the OpenAI Agents SDK (through OpenInference and OpenLLMetry). Arguments, results, and text are there only when the instrumentation captures message content ([details](https://github.com/simukappu/agentverify/blob/main/docs/reference.md#production-traces-from_otel)).

## Framework Integration

### Built-in Adapters

One call turns a framework's result into an `ExecutionResult`:

| Framework | Adapter | Input |
|---|---|---|
| [LangChain](https://github.com/langchain-ai/langchain) | `from agentverify.frameworks.langchain import from_langchain` | Legacy `AgentExecutor.invoke()` dict |
| [LangGraph](https://github.com/langchain-ai/langgraph) | `from agentverify.frameworks.langgraph import from_langgraph` | `create_react_agent` / `create_supervisor` result dict, and LangChain 1.x `create_agent` result |
| [Strands Agents](https://github.com/strands-agents/sdk-python) | `from agentverify.frameworks.strands import from_strands` | The `Agent` after the call (its `messages` hold the conversation; the `AgentResult` does not). Token usage is the last call's |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | `from agentverify.frameworks.openai_agents import from_openai_agents` | `RunResult` |
| [Pydantic AI](https://github.com/pydantic/pydantic-ai) | `from agentverify.frameworks.pydantic_ai import from_pydantic_ai` | `AgentRunResult` (pass `agent_name=` to name the steps' agent) |
| [Google ADK](https://github.com/google/adk-python) | `from agentverify.frameworks.google_adk import from_google_adk` | The events of `Runner.run()` / `run_async()`, streamed or not |
| [CrewAI](https://github.com/crewAIInc/crewAI) | `from agentverify.frameworks.crewai import from_crewai` | `CrewOutput` from `crew.kickoff()` (token usage is the crew total) |

LangChain 1.x `create_agent` returns a LangGraph graph, so pass its result to `from_langgraph`.

```python
from agentverify.frameworks.strands import from_strands

weather_agent("What's the weather in Seattle?")
execution_result = from_strands(weather_agent)  # the agent keeps its messages: clear them between tests
```

The legacy LangChain `AgentExecutor` keeps no token usage in its result: pass the history, `from_langchain(result, messages=memory.chat_memory.messages)`.

### Custom Converters

For other frameworks, build an `ExecutionResult` from your agent's output using a small converter function. See [`examples/custom-converter-python-agent/`](https://github.com/simukappu/agentverify/tree/main/examples/custom-converter-python-agent) for a complete reference: an Anthropic SDK ReAct agent paired with a ~80-line `converter.py`, a recorded cassette, and step-level tests.

## Supported LLM Providers

Install the extra for the SDK your agent uses:

| Provider | Extra |
|---|---|
| OpenAI | `pip install "agentverify[openai]"` |
| Amazon Bedrock | `pip install "agentverify[bedrock]"` |
| Google Gemini | `pip install "agentverify[gemini]"` |
| Anthropic | `pip install "agentverify[anthropic]"` |
| LiteLLM | `pip install "agentverify[litellm]"` |
| All providers | `pip install "agentverify[all]"` |

OpenAI models on Bedrock can be reached through boto3 or the OpenAI SDK; see [docs/cassettes.md](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#recorded-and-unsupported-calls) for which provider records each route.

## LLM Mocking with MockLLM

`MockLLM` answers the agent's LLM calls with responses written in the test: for routing logic before anything is recorded, or for responses a real model rarely gives (errors, edge cases). Use cassettes for real model output and to catch prompt regressions.

```python
import pytest
from agentverify import (
    MockLLM, mock_response, ToolCall,
    assert_tool_calls, assert_no_tool_call,
)

def test_agent_routes_to_weather_tool():
    with MockLLM([
        mock_response(tool_calls=[("get_weather", {"city": "Tokyo"})]),
        mock_response(content="Tokyo is sunny, 22°C."),
    ], provider="openai") as rec:
        my_agent("What's the weather in Tokyo?")

    result = rec.to_execution_result()
    assert_tool_calls(result, expected=[ToolCall("get_weather", {"city": "Tokyo"})])
    assert_no_tool_call(result, forbidden_tools=["delete_user"])
```

Provide one `mock_response(content=..., tool_calls=[...])` per LLM call the agent makes ([arguments](https://github.com/simukappu/agentverify/blob/main/docs/reference.md#mockllm-and-mock_response)); one call too many raises `CassetteMissingRequestError`, so an under-specified test fails loudly.

## CI Integration

### GitHub Actions

Replay on every PR needs no secret. A scheduled job re-records the stale cassettes, then measures the live model with a budget (live runs call the model and do not replay, so the fresh recordings are what later samples are compared with):

```yaml
name: Agent tests
on:
  pull_request:
  schedule:
    - cron: "0 3 * * 1"   # Mondays

jobs:
  replay:
    if: github.event_name == 'pull_request'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.14"}
      - run: pip install -r requirements.txt   # your project's deps, including agentverify[...]
      - run: pytest                            # cassettes replay: no API key, no cost

  measure:
    if: github.event_name == 'schedule'
    runs-on: ubuntu-latest
    permissions:
      contents: read
      id-token: write   # for the AWS role below: no long-lived key in the repository
    steps:
      - uses: aws-actions/configure-aws-credentials@v6
        with:
          role-to-assume: ${{ vars.BEDROCK_ROLE_ARN }}   # a role that may only invoke the Bedrock models you use
          aws-region: us-west-2
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.14"}
      - run: pip install -r requirements.txt
      - run: pytest --cassette-mode=record-stale --cassette-max-age=30d
        continue-on-error: true   # a test that fails after re-recording broke on today's model
      - run: pytest --agentverify-live --agentverify-runs=5 --agentverify-max-calls=500 --agentverify-results=results.jsonl
        continue-on-error: true   # a pass rate, not a gate
      - uses: actions/upload-artifact@v7
        with:
          name: measurements
          path: |
            results.jsonl
            tests/**/cassettes/
```

The job uploads the re-recorded cassettes and the pass rates; review the cassette diffs before committing them. Both steps always run, and a failing one shows as failed. The model here is on Amazon Bedrock, reached through GitHub's OIDC role, so the repository holds no key; for another provider, pass its key from `secrets` in `env:` instead, such as `env: {OPENAI_API_KEY: "${{ secrets.OPENAI_API_KEY }}"}` in place of the AWS step. Cassettes live in a `cassettes/` directory next to each test file by default.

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

Every error, the cassette ones included, extends `AgentVerifyError`, which extends `AssertionError`, so pytest reports it as a test failure. The [API reference](https://github.com/simukappu/agentverify/blob/main/docs/reference.md#errors) lists them with what raises each.

## Examples

The [`examples/`](https://github.com/simukappu/agentverify/tree/main/examples) directory contains end-to-end examples with real agent frameworks and MCP servers. Each example ships with pre-recorded cassettes, so tests run without any API keys.

| Example | Framework | Description |
|---|---|---|
| [`strands-weather-forecaster`](https://github.com/simukappu/agentverify/tree/main/examples/strands-weather-forecaster) | Strands Agents + Bedrock | Two-step ReAct that discovers a forecast URL, then calls it (the [Real-World Example](#real-world-example)) |
| [`openai-agents-llm-as-a-judge`](https://github.com/simukappu/agentverify/tree/main/examples/openai-agents-llm-as-a-judge) | OpenAI Agents SDK | Probabilistic generator ↔ evaluator refinement loop, frozen into a deterministic test: round 2 must consume round 1's feedback |
| [`openai-agents-litellm-provider`](https://github.com/simukappu/agentverify/tree/main/examples/openai-agents-litellm-provider) | OpenAI Agents SDK + LiteLLM + Bedrock | Async agent (`Runner.run` → `litellm.acompletion`) with a weather tool, cassette opened inside a coroutine |
| [`google-adk-agent-team`](https://github.com/simukappu/agentverify/tree/main/examples/google-adk-agent-team) | Google ADK + LiteLLM + Bedrock | The ADK tutorial's agent team: a weather agent delegating greetings and farewells to sub-agents, with the delegation route and each agent's tools asserted |
| [`langgraph-multi-agent-supervisor`](https://github.com/simukappu/agentverify/tree/main/examples/langgraph-multi-agent-supervisor) | LangGraph + OpenAI | Research + math multi-agent handoff; each `add` must consume the previous running total, across string and number types |
| [`langchain-issue-triage`](https://github.com/simukappu/agentverify/tree/main/examples/langchain-issue-triage) | LangChain + OpenAI + MCP | Triages GitHub issues via a GitHub MCP server: the `issue_number` read must come from the listing, the reads must succeed, and `close_issue` is never called |
| [`custom-converter-python-agent`](https://github.com/simukappu/agentverify/tree/main/examples/custom-converter-python-agent) | Anthropic SDK (no framework) | Reference for writing a custom converter: a hand-rolled ReAct loop calling the Anthropic Messages API directly |
| [`mcp-server`](https://github.com/simukappu/agentverify/tree/main/examples/mcp-server) | (shared utility) | Mock GitHub MCP server for token-free testing |

To run one, install agentverify and the example from a clone of this repository, then run its tests:

```bash
git clone https://github.com/simukappu/agentverify.git && cd agentverify
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -e "examples/langchain-issue-triage[dev]"
cd examples/langchain-issue-triage && pytest
```

See each example's README for what its tests check and how to re-record its cassette.

## Benchmark

[`benchmarks/execution-model-trajectory/`](https://github.com/simukappu/agentverify/tree/main/benchmarks/execution-model-trajectory) measures the same tool-trajectory assertion written three ways for CI (agentverify in pytest, DeepEval, and an AgentCore Evaluations code-based evaluator), recording lines of code, wall time, API calls, cost, and CI secrets for each.

## Roadmap

We want agentverify to become the way people regression-test and measure agents: tests that live next to the agent code, in git, reviewed in PRs alongside the prompt and tool changes that affect them, and run again against the live model to show what the replay hides.

- MCP testing helpers: pin an MCP server's tool schemas, so a server upgrade that changes them fails a test

## Reference

[docs/reference.md](https://github.com/simukappu/agentverify/blob/main/docs/reference.md) is the API reference: every public name and pytest option, with where it is described, plus what this README only mentions (`LLMCassetteRecorder` without the fixture, `on_missing`, `@cassette_tool`, `step_probe`, the result objects, `MockLLM`, `from_otel`, every error). [docs/cassettes.md](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md), [docs/tool-results.md](https://github.com/simukappu/agentverify/blob/main/docs/tool-results.md), [docs/handoffs.md](https://github.com/simukappu/agentverify/blob/main/docs/handoffs.md), [docs/runtime-verification.md](https://github.com/simukappu/agentverify/blob/main/docs/runtime-verification.md), [docs/live-runs.md](https://github.com/simukappu/agentverify/blob/main/docs/live-runs.md), and [docs/faults.md](https://github.com/simukappu/agentverify/blob/main/docs/faults.md) hold the details behind the cassette, tool result, handoff, runtime verification, live run, and fault sections.

## Changelog

See [CHANGELOG.md](https://github.com/simukappu/agentverify/blob/main/CHANGELOG.md) for release history.

## License

[MIT](https://github.com/simukappu/agentverify/blob/main/LICENSE)

## Contributing

Contributions welcome. Please open an issue first to discuss what you'd like to change. See [CONTRIBUTING.md](https://github.com/simukappu/agentverify/blob/main/CONTRIBUTING.md) for commit, CHANGELOG, and coverage conventions.

Development setup:

```bash
git clone https://github.com/simukappu/agentverify.git
cd agentverify
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
pytest
```
