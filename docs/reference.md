# API Reference

Every public name, what it is for, and where it is described. Names are imported from `agentverify` unless another module is given.

## Index

| Area | Names | Described in |
|---|---|---|
| Results | `ExecutionResult`, `Step`, `ToolCall`, `TokenUsage`, `Handoff` | [Build an ExecutionResult](frameworks.md#build-an-executionresult), [Result Objects](#result-objects) |
| Matchers | `ANY`, `MATCHES`, `LT`, `LE`, `GT`, `GE`, `BETWEEN`, `ONE_OF`, `NONE_OF`, `AGE_AT_MOST` (temporal conditions only), `OrderMode` | [Assertion Modes](assertions.md#assertion-modes) |
| Assertion labels | `tag=` on every `assert_*` (live runs), `assert_that` for a plain condition, `raising()` for code that needs an assertion to raise | [live-runs.md](live-runs.md#every-assertion-on-every-run) |
| Tool call assertions | `assert_tool_calls`, `assert_no_tool_call`, `assert_tool_calls_allowed`, `assert_all` | [Assertion Modes](assertions.md#assertion-modes), [Allowed Tools](assertions.md#allowed-tools) |
| Budgets and output | `assert_cost`, `assert_latency`, `assert_final_output` | [Budgets and Final Output](assertions.md#budgets-and-final-output) |
| Step assertions | `assert_step`, `assert_step_output`, `assert_step_uses_result_from`, `step_probe`, `ProbeHandle` | [Step-Level Assertions](assertions.md#step-level-assertions), [`step_probe`](#step_probe) |
| Handoffs | `assert_handoffs`, `assert_no_handoff` | [Multi-Agent Handoffs](assertions.md#multi-agent-handoffs), [handoffs.md](handoffs.md) |
| Tool results | `assert_tool_invocation_succeeded`, `assert_no_tool_errors`, `assert_tool_result_matches`, `assert_retry_count` | [Tool Result Assertions](assertions.md#tool-result-assertions), [tool-results.md](tool-results.md) |
| What the model was sent | `iter_request_texts`, `assert_no_credential_urls` (`agentverify.credentials.CREDENTIAL_QUERY_NAMES`) | [README](assertions.md#checking-what-the-model-was-sent), [cassettes.md](cassettes.md#checking-what-the-model-was-sent) |
| Cassettes | the `cassette` fixture, `LLMCassetteRecorder`, `CassetteMode`, `cassette_tool`, `SanitizePattern`, `DEFAULT_PATTERNS`, `OnMissingRequest` | [Record & Replay](../README.md#record--replay-with-cassettes), [cassettes.md](cassettes.md), [below](#llmcassetterecorder-without-the-fixture) |
| Comparing cassettes | `cassette_diff`, the `agentverify diff` command | [cassettes.md](cassettes.md#comparing-cassettes) |
| Faults | `mutate_cassette`, `ToolResultMutation`, `AppliedMutation`, `cassette(tool_mutations=...)`, the changes in `agentverify.faults` | [faults.md](faults.md) |
| Judge calibration | `calibrate_judge`, `JudgePair`, `CalibrationReport` | [faults.md](faults.md#calibrating-a-judge) |
| Cost per task | `estimate_cost`, `load_prices`, `Price`, `Prices`, the `agentverify(group=..., max_cost_p90=..., max_cost_per_pass=..., max_duration_p90_ms=...)` marker, `--agentverify-prices` and the `agentverify_prices` setting, the `agentverify compare` command, `TokenUsage.cache_read_tokens` / `cache_write_tokens`, `Step.model` | [live-runs.md](live-runs.md#cost-per-task) |
| Checking schedules | `detection_power`, `DetectionPower`, the `agentverify power` command | [live-runs.md](live-runs.md#how-often-to-check) |
| Mocking | `MockLLM`, `mock_response` | [LLM Mocking with MockLLM](frameworks.md#llm-mocking-with-mockllm), [below](#mockllm-and-mock_response) |
| Framework adapters | `agentverify.frameworks.<framework>.from_<framework>` | [Built-in Adapters](frameworks.md#built-in-adapters) |
| Runtime verification | `Trace` (with `matching`), `Event`, `from_events`, `assert_trajectory`, `check_trajectory`, `Violation`, `rule_coverage`, `RuleCoverage`, `agentverify.temporal` (`call`, `event`, `before`, `after`, `never`, `eventually`, `once_per`, `never_after`, `never_between`, `exclusive`, `AGE_AT_MOST`, `Violation`, and the types `Pattern` and `Rule` for annotations; subclassing `Rule` is not supported), `assert_tool_calls_authorized` | [Runtime Verification](../README.md#runtime-verification), [runtime-verification.md](runtime-verification.md) |
| Traces | `from_otel` (also `agentverify.traces.from_otel`) | [Production Traces](assertions.md#production-traces), [below](#production-traces-from_otel) |
| pytest | the `agentverify` marker (`runs=`, `min_pass_rate=`, `collect=`), `--agentverify-runs`, `--agentverify-max-calls`, `--agentverify-max-tokens`, `--agentverify-samples`, `--agentverify-results`, `--cassette-mode`, `--no-cassette-match-requests`, `--cassette-max-age`, `--cassette-expired`, `--cassette-drift`, `--cassette-report`, `--agentverify-live`, the `agentverify_cassette_max_age`, `agentverify_cassette_drift`, and `agentverify_before_write` settings | [Record & Replay](../README.md#record--replay-with-cassettes), [Live Runs](../README.md#live-runs-and-measuring), [live-runs.md](live-runs.md), [cassettes.md](cassettes.md) |
| Errors | every `*Error` | [Errors](#errors) |

Names in the measuring and runtime verification rows (live-run samples and results, `tag=` and `collect=`, `cassette_diff`, faults, judge calibration, checking schedules, traces, temporal rules, Dogwood checks, and the matchers `LT`, `LE`, `GT`, `GE`, `BETWEEN`, `ONE_OF`, `NONE_OF`, and `AGE_AT_MOST`) are **provisional** until 1.1: their names and shapes may still change in a 1.x release, with a deprecation warning first where possible. Everything else follows semantic versioning; see [compatibility.md](compatibility.md).

The sections below cover what the README only mentions.

## `LLMCassetteRecorder` Without the Fixture

The `cassette` fixture builds an `LLMCassetteRecorder`; outside pytest, or to place the file yourself, build one directly. It takes the same options, and the pytest settings and command-line options (mode, expiry, drift) do not apply to it:

```python
from agentverify import CassetteMode, LLMCassetteRecorder

with LLMCassetteRecorder("tests/cassettes/weather.yaml", mode=CassetteMode.REPLAY, provider="bedrock") as rec:
    run_my_agent("What's the weather in Seattle?")
result = rec.to_execution_result()
```

| Argument | Default | Meaning |
|---|---|---|
| `cassette_path` | | The cassette file (`.yaml` or `.json`) |
| `mode` | `CassetteMode.AUTO` | `AUTO`, `RECORD`, `REPLAY`, `RECORD_MISSING`, or `RECORD_STALE` (see the [modes](../README.md#record--replay-with-cassettes)). The fixture also takes the values as strings (`mode="replay"`) |
| `provider` | `"openai"` | `"openai"`, `"anthropic"`, `"bedrock"`, `"gemini"`, `"litellm"`, or an `LLMProviderAdapter` instance |
| `on_missing` | `OnMissingRequest.ERROR` | What a replayed request or tool call with no recording does; see below |
| `match_requests` | `True` | [Request matching](cassettes.md#request-matching) |
| `match_ignore` | `None` | Regular expressions left out of request matching and drift |
| `sanitize` | `True` | [Sanitization](cassettes.md#sanitization): `True`, `False`, or a list of `SanitizePattern` |
| `replay_tools` | `True` | [Tool replay](cassettes.md#tool-replay) |
| `max_age` / `on_expired` | `None` / `"error"` | [Expiry](cassettes.md#expiry-and-the-cassette-report) |
| `drift` / `drift_ignore` | `"off"` / `None` | [Drift](cassettes.md#drift) |
| `tool_mutations` | `None` | [Faults in tool results](faults.md) |

The fixture adds `cassette_dir` (default: a `cassettes/` directory next to the test file).

### Requests With No Recording

By default, a replayed LLM request the cassette has no response for raises `CassetteMissingRequestError` (the message gives the request number and how many responses the cassette has), and a tool call with no recorded result raises `CassetteToolMismatchError`. With `on_missing=OnMissingRequest.FALLBACK` (`on_missing="fallback"` in the fixture), both go to the real API or tool instead, and nothing new is saved:

```python
with cassette("weather.yaml", provider="openai", on_missing="fallback") as rec:
    run_my_agent("What's the weather in Tokyo and Paris?")  # Paris was not recorded: it calls the API
```

## `@cassette_tool`

For a hand-written agent whose tools no built-in hook covers. Outside a cassette the function runs as usual; inside one, its calls are recorded and replayed like a framework's tools. It works on sync and async functions and on methods (`self` / `cls` are not recorded). `name=` sets the recorded tool name (default: the function's name). Put it under a framework's own `@tool` decorator; the signature is kept for schema generation:

```python
from agentverify import cassette_tool

@cassette_tool
def get_weather(city: str) -> str:
    return http_get(f"https://weather.example/{city}")

@cassette_tool(name="fetch")
async def fetch_page(url: str) -> str:
    ...
```

## `step_probe`

`step_probe(name, output=None)` marks a step of your own in the agent's code ([example](assertions.md#workflow-style-agents-with-step_probe)). It yields a `ProbeHandle`:

- `handle.set_tool_result(result, is_error=False)`: attach a tool result to the step; `is_error=True` marks it a failed call for the [tool result assertions](tool-results.md)
- `handle.set_output(value)`: set the step's text output (the same as `output=`)

LLM calls made inside the block join the step. Outside a cassette or `MockLLM`, the probe does nothing.

## Result Objects

`ExecutionResult.from_dict()` accepts these keys (`from_json()` takes the same as JSON, and `to_dict()` / `to_json()` write them):

| Key | Type | Description |
|---|---|---|
| `steps` | `list[dict]` | Each step has `index` (int), `source` (`"llm"` / `"probe"` / `"tool"`), `tool_calls` (list), `tool_results` (list), `tool_results_meta` (list or None, see [tool-results.md](tool-results.md)), `output` (str or None), `input_context` (dict or None), `name` (str or None), `agent` (str or None), `model` (str or None), `token_usage` (dict or None), `duration_ms` (float or None) |
| `tool_calls` | `list[dict]` | A shortcut for one step: when `steps` is absent, the calls become a single step. Each has `name` (str, required), `arguments` (dict), `result` (any), `call_id` (str) |
| `token_usage` | `dict` or `None` | `{"input_tokens": int, "output_tokens": int}`, and `cache_read_tokens` / `cache_write_tokens` when not zero (`input_tokens` counts them too). `None` when not known in full: a cassette or `from_otel` gives `None` when a call reported no usage |
| `total_cost_usd` | `float` or `None` | Filled by a cassette when the models have prices ([prices](live-runs.md#cost-per-task)); otherwise set it yourself, or use `estimate_cost(result)` |
| `duration_ms` | `float` or `None` | Wall-clock time, filled in by the `cassette` fixture and `MockLLM` |
| `final_output` | `str` or `None` | The agent's final text |
| `handoffs` | `list[dict]` or `None` | `{"from_agent", "to_agent", "step"}` entries; without it, handoffs come from the steps' `agent` ([handoffs.md](handoffs.md)) |
| `reported_tokens` | `int`, when present | When `token_usage` is `None` because a call reported no usage, the tokens the other calls reported: a lower bound that `assert_cost` still checks. Written by `to_dict()` only then |

- `ExecutionResult.from_dict()`, `from_json()`, `to_dict()`, `to_json()`: see [Build an ExecutionResult](frameworks.md#build-an-executionresult)
- `ExecutionResult.from_flat_tool_calls(tool_calls, *, token_usage=None, total_cost_usd=None, duration_ms=None, final_output=None)`: a single-step result from a list of `ToolCall`s
- `ExecutionResult.tool_calls`: every step's tool calls in order; `steps`, `handoffs`, `final_output`, `token_usage`, `total_cost_usd`, `duration_ms`
- `Step.has_tool_error()`: whether any tool result at the step is a known error; `Step.tool_result_is_error(i)`: `True`, `False`, or `None` (unknown) for result `i`
- `ToolCall(name, arguments, result=None, call_id=None, at=None)`: `call_id` and `at` (when the call started, from a cassette recorded by 0.14.0 or later) are not compared
- `TokenUsage(input_tokens, output_tokens, cache_read_tokens=0, cache_write_tokens=0)` and its `total_tokens`: `input_tokens` counts every input token, cached or not
- `Handoff(from_agent, to_agent, step=None)`

## `assert_tool_calls_allowed` Conditions

The conditions are a small part of JSON Schema, as tool parameter schemas use it: `type`, `enum`, `const`, `minimum`, `maximum`, `minLength`, `maxLength`, `pattern`, `required`, `properties`, and `additionalProperties`. Any other keyword raises `ValueError` rather than being ignored. Values are compared strictly: booleans are never numbers, `number` takes no NaN or infinity, `enum` and `const` compare types (`True` is not `1`), and, unlike JSON Schema, `integer` takes no float such as `3.0`. A failure (`ToolPolicyError`) lists each call outside the policy with its position, `call_id`, and reasons.

## `assert_step_uses_result_from`

`assert_step_uses_result_from(result, step, depends_on, via="any")` looks for any value step `depends_on` produced (its `tool_results`, `tool_calls[*].result`, or `output`; `via="tool_result"` or `"output"` keeps one) inside step `step`'s `input_context` or `tool_calls[*].arguments`. Strings are matched as substrings; numbers and booleans structurally, inside containers too; JSON text in tool results is read as the values it holds. `step` and `depends_on` take a step's index or name.

For example, if step 0's `list_issues` returned `[{"number": 1}, {"number": 2}]` and step 1 called `get_issue(issue_number=2)`, the `2` that step 0 produced is in step 1's arguments, and the assertion passes. The [LangChain issue triage example](https://github.com/simukappu/agentverify/tree/main/examples/langchain-issue-triage) checks this. On cassette replay, each step's tool results are read from the request that continues its conversation, where the agent sent them back to the model.

## `MockLLM` and `mock_response`

`MockLLM(responses, provider="openai")` answers the agent's LLM calls with `responses` in order, and raises `CassetteMissingRequestError` when the agent makes more calls than were given. `mock_response()` builds one response:

- `content`: the text the model returns
- `tool_calls`: `(name, arguments)` tuples or `{"name": ..., "arguments": ...}` dicts; add `"id"` for a fixed tool call id (otherwise each call gets a unique one)
- `input_tokens` / `output_tokens`: token usage to report

Tools run for real under `MockLLM`.

## Production Traces (`from_otel`)

`agentverify.traces.from_otel(source)` reads an OTLP JSON file or document, or the spans of the OpenTelemetry SDK (`InMemorySpanExporter.get_finished_spans()`), and returns one `ExecutionResult` per trace. Each model call becomes a step with its tool calls (each with its `result`), tool results and errors, token usage, and agent; agent changes become [handoffs](handoffs.md). Tested with the traces of Strands Agents, Pydantic AI, and Google ADK, and of the OpenAI Agents SDK through OpenInference and OpenLLMetry.

- Arguments, results, and text are in a trace only when the instrumentation captures message content. Without it, steps still carry tool names, errors, agents, and token usage.
- Tool results keep the shape the trace stores them in, which can differ from what the framework adapter returns for the same run (Strands stores the result's content blocks, ADK a `{"result": ...}` dict).

## Errors

Every error extends `AgentVerifyError`, which extends `AssertionError`, so pytest reports them as test failures. All are in `agentverify.errors` and exported from `agentverify`.

| Error | Raised by |
|---|---|
| `ToolCallSequenceError` | `assert_tool_calls`, and `assert_step` on the step's tool calls |
| `SafetyRuleViolationError` | `assert_no_tool_call` |
| `ToolPolicyError` | `assert_tool_calls_allowed` |
| `CostBudgetError` | `assert_cost` (a limit that is not a finite number is a `ValueError` instead: a mistake in the test, not a failure of the agent) |
| `LatencyBudgetError` | `assert_latency` (likewise a `ValueError` for a limit that is not a finite number) |
| `FinalOutputError` | `assert_final_output` |
| `MultipleAssertionError` | `assert_all`, with every failure |
| `StepIndexError`, `StepNameNotFoundError`, `StepNameAmbiguousError` | step assertions given a step that does not exist or a name more than one step has |
| `StepOutputError` | `assert_step_output` |
| `StepAgentError` | `assert_step(agent=...)` |
| `StepDependencyError` | `assert_step_uses_result_from` |
| `HandoffError` | `assert_handoffs`, `assert_no_handoff` |
| `ToolInvocationError` | `assert_tool_invocation_succeeded`, `assert_no_tool_errors` |
| `ToolResultMatchError` | `assert_tool_result_matches` |
| `RetryBudgetError` | `assert_retry_count` |
| `CredentialURLError` | `assert_no_credential_urls` |
| `ConditionError` | `assert_that` |
| `TemporalRuleError` | `assert_trajectory` |
| `ToolAuthorizationError` | `assert_tool_calls_authorized` |
| `CassetteRequestMismatchError` | replay, when the request changed |
| `CassetteMissingRequestError` | replay or `MockLLM`, out of responses |
| `CassetteToolMismatchError` | replay, a tool call with no recorded result |
| `CassetteExpiredError` | replay, a cassette past its `max_age` |
| `CassetteNotFoundError` | replay mode with no cassette file (a `FileNotFoundError`, not an `AgentVerifyError`) |
| `CassetteDriftError` | replay with `drift="fail"` |
| `CassetteUnsupportedCallError` | an LLM call a cassette cannot record or replay |
