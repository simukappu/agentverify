# agentverify

[![PyPI](https://img.shields.io/pypi/v/agentverify)](https://pypi.org/project/agentverify/)
[![Downloads](https://img.shields.io/pepy/dt/agentverify)](https://pepy.tech/projects/agentverify)
[![CI](https://github.com/simukappu/agentverify/actions/workflows/ci.yml/badge.svg)](https://github.com/simukappu/agentverify/actions/workflows/ci.yml)
[![Coverage](https://coveralls.io/repos/github/simukappu/agentverify/badge.svg?branch=main)](https://coveralls.io/github/simukappu/agentverify?branch=main)
[![License](http://img.shields.io/badge/license-MIT-blue.svg?style=flat)](https://github.com/simukappu/agentverify/blob/main/LICENSE)

**Test AI agents deterministically in CI, measure them on the live model, and verify their runs against rules.**

agentverify is a pytest plugin, with a small `agentverify` command. The same tests do three things:

- **Test** what the agent did, deterministically: tool call sequences and arguments, step-to-step data flow, handoffs, tool results, cost and latency, and what the model was sent. Cassettes record the LLM and tool calls once and replay them in CI with no key and no cost, and fail when the prompt or a tool schema changed.
- **Measure** the agent on the live model: how often each assertion passes, what a solved task costs, and whether a change made either better or worse. Faults with a known answer, put into tool results, measure the judge you use.
- **Verify** its runs against rules about order and timing: an approval before acting, within ten minutes, once per approval, and the [Dogwood](https://github.com/dogwood-policy/dogwood) policies a tool gateway enforces.

![agentverify failure output: a supervisor that skipped the research agent, and a math step that ignored the previous step's result](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/multi-agent.png)

Adapters cover LangChain, LangGraph, Strands Agents, OpenAI Agents SDK, Pydantic AI, Google ADK, and CrewAI; LLM providers: OpenAI (Chat Completions and Responses), Amazon Bedrock, Google Gemini, Anthropic, and LiteLLM, sync or async, streamed or not. Cassettes are human-readable YAML: commit them to git and review them in PRs.

## Why I built this

When I started building agents that call tools in a loop, I ran into a failure mode that is easy to introduce and easy to miss: the agent calls the wrong tool, ignores a tool result, or quietly retries a failing call until the budget runs over. I wanted those caught in CI the way any other regression is. But the usual options did not fit. Mocking everything proves nothing, and running against a real LLM is unreliable, costs money, and needs an API key in CI.

What I wanted was boring. Run the agent once, record what it did, and assert on it in CI like any other function: the tool sequence, the arguments, the cost, the steps where one tool's output feeds the next. Review the recording in the PR next to the prompt change that produced it. No judge model, no scoring, no cloud account.

Then the next questions. A passing replay shows that one recorded run passed: how often does the live model pass, and what does a passed task cost? Running the same assertions against it again and again measures both, and faults with a known answer measure the judge you add on top. And some rules are about a whole run, such as an approval before acting: checking each run against them verifies it. agentverify still has no judge of its own.

This is probably for you if:

- You've shipped an agent that calls tools in a loop and need CI-safe regression tests for bugs like "it ignored the tool result" or "it called the wrong tool"
- You want prompt and tool changes reviewed in PRs via a concrete diff, not an informal "looks fine locally" signoff
- You're building on MCP servers and need to pin down which tools get called with which arguments
- You want token, cost, and latency budgets enforced in CI, not caught only on the billing dashboard
- You're choosing a model or a prompt and want to know what a solved task costs, not just the price per token
- You use an LLM judge and want to know how often it misses a broken run
- Your agent must keep rules about order, such as an approval before acting or the policies its tool gateway enforces, and you want each run checked against them

agentverify tests, measures, and verifies what the agent did. It runs next to a quality-evaluation tool, not instead of one:

- **On every PR: agentverify replay.** Assert what the agent did in pytest, and check the recorded runs against your rules. Replay calls no LLM and no tool, needs no secret or cloud account, and runs in seconds. The same assertions also run on [production traces](https://github.com/simukappu/agentverify/blob/main/docs/assertions.md#production-traces).
- **On a schedule: agentverify live runs.** The same tests against the live model, several runs each, for every assertion's pass rate, the cost per task, and the samples to compare ([Live Runs and Measuring](#live-runs-and-measuring)).
- **On staging, on a schedule: a judge-based evaluator** such as Amazon Bedrock AgentCore Evaluations, DeepEval, or LangSmith. Score answer quality and run datasets, where the judge model's cost is worth paying, and check the judge with [`calibrate_judge`](https://github.com/simukappu/agentverify/blob/main/docs/faults.md#calibrating-a-judge).

## Install

```bash
pip install agentverify
```

Requires Python 3.11+ and pytest 8+. (0.x releases also run on Python 3.10 and pytest 7.)

## Quick Start

Copy this into `test_agent.py` and run `pytest`: no LLM calls, no API keys, no cassettes, just assertions on an `ExecutionResult`.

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

> **Using a real agent framework?** See the [Real-World Examples](#real-world-examples) below, or the [Examples](#examples) table for every runnable sample.

## Real-World Examples

### Testing: Strands Weather Forecaster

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

`MATCHES(pattern)` is a regex matcher. See [Assertion Modes](https://github.com/simukappu/agentverify/blob/main/docs/assertions.md#assertion-modes) for `ANY`, `MATCHES`, `OrderMode`, and `partial_args`. The example's tests also check each ReAct step and that the second call uses the first one's result ([Step-Level Assertions](https://github.com/simukappu/agentverify/blob/main/docs/assertions.md#step-level-assertions)).

### Verifying: Strands Library Book Renewal

The [Library Book Renewal Agent](https://github.com/strands-agents/samples/tree/main/python/05-technical-use-cases/steering/library-book-renewal-agent), another official Strands sample, sets requirements for every renewal: the workflow, the data passed between tools, and at most 30 days. agentverify checks the first two as temporal rules over the run, and the 30-day limit with the sample's own [Cedar](https://cedarpolicy.com/) policy:

```python
from agentverify import assert_tool_calls_authorized, assert_trajectory
from agentverify.temporal import after, before, call, eventually

RENEWAL_RULES = [
    before(call("get_book_status", **{"result.status": "ACTIVE"}), call("renew_book"),
           same={"arguments.book_id": "arguments.book"}, name="check the book is not recalled before renewing it"),
    before(call("get_user_info"), call("renew_book"),
           same={"result.library_card_number": "arguments.library_card_number"}, name="renew with the card number from the user info"),
    after(call("renew_book", **{"result.success": True}), call("send_confirmation"),
          same={"arguments.book": "arguments.book_id"}, name="send a confirmation for the renewed book"),
]

# The rules hold in a run that renews nothing, so a run that should renew must show the renewal too
RENEWED = eventually(call("renew_book", **{"result.success": True, "result.book": "BOOK-123", "result.renewal_period": 14}))

# result = rec.to_execution_result() after replaying a run of the agent in a cassette
assert_trajectory(result, *RENEWAL_RULES, RENEWED)
assert_tool_calls_authorized(result, "policies/renewal.cedar", "policies/renewal.cedarschema", calls=call("renew_book"))
```

The sample's SOP version keeps every rule in five of its scenarios. The version with no instructions breaks them in four. Below are the checks on two of its recorded runs: one renews with the card number the user typed, without checking the book or sending a confirmation, and breaks all three rules; one renews for 90 days, and the 30-day policy denies it. How often such runs happen on the live model is measured in the example.

![The no-instructions version's runs checked: a renewal with the wrong card breaks three temporal rules, and a 90-day renewal is denied by the 30-day policy](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/runtime-verification.png)

The recorded runs and the tests are in [`examples/strands-library-book-renewal`](https://github.com/simukappu/agentverify/tree/main/examples/strands-library-book-renewal). More agents, from an LLM-as-a-judge loop to an ADK agent team, are in the [Examples](#examples).

## Record & Replay with Cassettes

Record real LLM API calls once, then replay them in CI. Zero cost, fully deterministic.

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

# Later runs: replay the cassettes (zero cost, deterministic)
pytest
# In CI, or to be sure nothing calls the API: a missing cassette fails instead
pytest --cassette-mode=replay
```

Cassettes are YAML (or JSON). There are five modes:

| Mode | Behavior |
|---|---|
| `AUTO` (default) | Replay if the file exists; otherwise call the real API, save nothing, and warn |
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

Async agents and overlapping calls are recorded too ([details](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#async-and-concurrent-calls)), and recordings are sanitized before they are saved: provider keys, Bearer tokens, and credential arguments and headers are redacted ([details](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md#sanitization)).

## What You Can Assert

Every assertion takes an `ExecutionResult`, from a cassette, a framework adapter (`from_langgraph`, `from_strands`, ...), a dict, or `MockLLM` ([how to build one](https://github.com/simukappu/agentverify/blob/main/docs/frameworks.md)). A tour, with the details in [docs/assertions.md](https://github.com/simukappu/agentverify/blob/main/docs/assertions.md):

```python
from agentverify import *

# Tool calls: exact, in order, or any order; partial arguments, ANY and MATCHES
assert_tool_calls(result, [ToolCall("search", {"query": MATCHES(r"Tokyo")})], order=OrderMode.IN_ORDER, partial_args=True)
assert_no_tool_call(result, forbidden_tools=["delete_user"])
assert_tool_calls_allowed(result, allowed={"get_weather": {"type": "object", "properties": {"city": {"type": "string"}}}})

# Steps: what each LLM call did, and whether step 2 used what step 1 returned
assert_step(result, step=1, expected_tool=ToolCall("search_flights", {"city": "Tokyo"}))
assert_step_uses_result_from(result, step=2, depends_on=1)

# Multi-agent routing
assert_handoffs(result, expected=[Handoff("supervisor", "research_expert")], order=OrderMode.IN_ORDER)

# Tool results: the call worked, the result has what it should, retries stayed in budget
assert_tool_invocation_succeeded(result, step=1)
assert_tool_result_matches(result, step=1, contains="temperature")
assert_retry_count(result, tool_name="http_request", max_retries=2)

# Budgets and the answer
assert_cost(result, max_tokens=500, max_cost_usd=0.01)
assert_final_output(result, contains=["Tokyo", "22°C"], case_sensitive=False)

# What the model was sent: no presigned links or tokens in any request
assert_no_credential_urls("tests/cassettes/camera_history.yaml")
```

![An MCP agent's tool calls outside the allow list: a list_issues call with state 'all', and a get_issue call on another repository](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/safety.png)

`assert_all` collects every failure at once, `step_probe` marks steps of your own in workflow-style agents, and `from_otel` runs the same assertions on OpenTelemetry traces from production ([docs](https://github.com/simukappu/agentverify/blob/main/docs/assertions.md#production-traces)).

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

The same runs measure what a task costs. Each run records its cost (priced call by call from LiteLLM's table, or a prices file of your own), tokens, and LLM and tool time. Tests of the same difficulty share a `group=`, and the results file gets the cost per passed run, since a failed run costs money too.

Change the prompt, the model, or a tool, run again, and `agentverify compare` shows whether the cost per pass went down, and whether the pass rate went down with it. `max_cost_per_pass=` and `max_cost_p90=` fail a live test that goes over ([docs](https://github.com/simukappu/agentverify/blob/main/docs/live-runs.md#cost-per-task)).

```bash
agentverify compare before.jsonl after.jsonl --by group
```

![agentverify compare on the library example: Claude Haiku 5.5 to Amazon Nova Micro lowers the cost per pass and the pass rate; Claude Haiku 5.5 to GPT-6 Luna lowers the cost per pass with no clear change in the pass rate](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/cost-compare.png)

In the [library example](https://github.com/simukappu/agentverify/tree/main/examples/strands-library-book-renewal#cost-per-renewal), two models cost less per renewal than Claude Haiku 5.5. Amazon Nova Micro, cheaper per token, also passes less often. GPT-6 Luna, the same price per token, takes fewer tokens, and its pass rate shows no clear change.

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

## Runtime Verification

Some rules are about a whole run, not a single call: what must come before, what must follow, within how long, how many times. `assert_trajectory` checks such temporal rules against a trace: a cassette's run, as in the [library example](#verifying-strands-library-book-renewal), or a log of your own, such as a tool gateway's records with the approvals a person gave outside the model's conversation. `assert_tool_calls_authorized` decides each call against the Dogwood or Cedar policies the gateway enforces, so the same policy file serves the gateway and the tests (`pip install "agentverify[dogwood]"`).

```python
from datetime import timedelta
from agentverify import assert_trajectory, from_events
from agentverify.temporal import before, call, event, never, once_per

assert_trajectory(
    from_events("gateway.jsonl"),
    # the gateway's log also has the calls it held back for a confirmation: check the ones it ran
    before(event("confirmation", approved=True), call("door.lock", decision="allowed"),
           same={"confirmationId": "confirmation_id"}, within=timedelta(minutes=10)),
    once_per(call("door.lock", decision="allowed"), key="confirmation_id"),
    never(call("door.unlock")),
)
```

This is runtime verification, a lightweight formal method: the rules have a precise meaning, and each check is deterministic, but it covers the runs you observe, not every possible run (that would take formal verification, a proof). The trace format, the rules, Dogwood, and related work are in [docs/runtime-verification.md](https://github.com/simukappu/agentverify/blob/main/docs/runtime-verification.md).

## CI

Committed cassettes replay on every PR with no API key or secret: run `pytest --cassette-mode=replay`, which fails on a missing cassette instead of calling the API. A scheduled job can also re-record the stale cassettes and measure the live model with a budget; the GitHub Actions workflow for both is in [docs/ci.md](https://github.com/simukappu/agentverify/blob/main/docs/ci.md).

## Examples

The [`examples/`](https://github.com/simukappu/agentverify/tree/main/examples) directory contains end-to-end examples with real agent frameworks and MCP servers. Each example ships with pre-recorded cassettes, so tests run without any API keys.

| Example | Framework | Description |
|---|---|---|
| [`strands-weather-forecaster`](https://github.com/simukappu/agentverify/tree/main/examples/strands-weather-forecaster) | Strands Agents + Bedrock | Two-step ReAct that discovers a forecast URL, then calls it (the [Real-World Example](#testing-strands-weather-forecaster)) |
| [`strands-library-book-renewal`](https://github.com/simukappu/agentverify/tree/main/examples/strands-library-book-renewal) | Strands Agents + Bedrock | The official Library Book Renewal sample: its requirements as temporal rules and its own Cedar policy (the [Real-World Example](#verifying-strands-library-book-renewal)), and the cost per renewal of its three versions on three low-priced models |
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

We want agentverify to become the way people test, measure, and verify agents: tests that live next to the agent code, in git, reviewed in PRs alongside the prompt and tool changes that affect them, run again against the live model, and checked against the rules each run must keep.

- MCP testing helpers: pin an MCP server's tool schemas, so a server upgrade that changes them fails a test

Planned for 1.1:

- Replay blocks calls through every provider SDK that agentverify records, not only the cassette's own provider's
- While a framework tool runs for real during replay, MCP calls made by other tasks or threads are replayed too
- Rules over a trace say "pending" or "unknown" for a run cut short or not fully observed ([#20](https://github.com/simukappu/agentverify/issues/20))
- The measuring and runtime verification APIs, provisional until 1.1, are reviewed to become stable

## Documentation

| | |
|---|---|
| [Assertions](https://github.com/simukappu/agentverify/blob/main/docs/assertions.md) | every assertion, step-level checks, handoffs, tool results, what the model was sent, production traces, error messages |
| [Cassettes](https://github.com/simukappu/agentverify/blob/main/docs/cassettes.md) | what is recorded, streaming, tool replay, request matching, drift, re-recording, diffs, expiry, sanitization |
| [Frameworks, providers, and mocking](https://github.com/simukappu/agentverify/blob/main/docs/frameworks.md) | building an `ExecutionResult`, the adapters, custom converters, provider extras, `MockLLM` |
| [Live runs](https://github.com/simukappu/agentverify/blob/main/docs/live-runs.md) | samples, every assertion's pass rate, cost per task and `agentverify compare`, the results file, budgets, re-check schedules |
| [Faults and judges](https://github.com/simukappu/agentverify/blob/main/docs/faults.md) | faults in tool results, judge calibration |
| [Runtime verification](https://github.com/simukappu/agentverify/blob/main/docs/runtime-verification.md) | traces, temporal rules, Dogwood policies, related work |
| [Tool results](https://github.com/simukappu/agentverify/blob/main/docs/tool-results.md) and [handoffs](https://github.com/simukappu/agentverify/blob/main/docs/handoffs.md) | how each framework's errors and handoffs are read |
| [CI](https://github.com/simukappu/agentverify/blob/main/docs/ci.md) | the GitHub Actions workflow |
| [API reference](https://github.com/simukappu/agentverify/blob/main/docs/reference.md) | every public name and option, and every error |
| [Compatibility](https://github.com/simukappu/agentverify/blob/main/docs/compatibility.md) | versioning, what is stable and what is provisional, old cassettes, supported Python, pytest, and frameworks |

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
