# Changelog

## 1.0.3 (2027-01-01)

### Security

- **Recording redacts more credentials**: `aws_secret_access_key`, `oci_key`, `passwd`, `Proxy-Authorization` and Functions keys, lowercase bearer tokens, PEM private keys, and passwords or credential query values in URLs and `extra_query`.
- **Replay applies today's redaction to older cassettes too**, so a cassette recorded before a rule was added still matches.
- **Text from cassettes and providers is printed without escape sequences** by `agentverify diff` and `compare`, in the terminal summaries, and in replay errors, so it cannot hide or rewrite what a reviewer sees.
- **JSON nested too deep to walk is kept as text** in traces, events, tool results, and arguments, instead of raising `RecursionError`; a cassette or trace file nested that deep raises `ValueError`.
- **`assert_no_credential_urls` checks for JWTs in linear time**; a long run of `eyJ` with no dot took quadratic time.
- **Replaying a recorded tool error never imports a module**, directly or through a module's `__getattr__`; an exception type whose module is not loaded replays as `ReplayedToolError`, as one that cannot be rebuilt already did.
- **On replay, a LiteLLM `acompletion()` made while another thread is in `completion()` is replayed** too, not sent to the API.
- **A YAML cassette is checked before it is built**: refused when its aliases expand past ten million values, nest too deep, or refer to themselves, or it uses merge keys, `!!pairs`, `!!omap`, or a base-60 number too long to build. Ordinary aliases still load.
- **`sanitize=None` means the default redaction**, as in the sanitize functions, instead of turning redaction off; only `sanitize=False` does.
- **The issue triage example gives its agent only read-only GitHub tools.** The issues it reads can be written by anyone, and the real server can also comment, commit, and merge.

### Documentation

- **docs/cassettes.md says a cassette intercepts only its own provider's SDK on replay**, and the README lists what is planned for 1.1.

## 1.0.2 (2026-12-30)

### Bug Fixes

- **`from_otel` gives a tool span that starts with the next model call to the call before it**, or to a call whose output names the tool, and warns when the times leave more than one call possible ([#7](https://github.com/simukappu/agentverify/issues/7)).
- **An OTLP end time of `"0"` counts as no end time** in `from_otel`, not as a negative duration.

## 1.0.1 (2026-12-29)

### Bug Fixes

- **`from_otel` orders spans by integer nanoseconds**, so a tool span less than a microsecond before the next model call stays with the step that called it. Float milliseconds made them equal. Thanks to @Neomundi-Labs for the reduced case ([#7](https://github.com/simukappu/agentverify/issues/7)).

## 1.0.0 (2026-12-27)

The first stable release: what [docs/compatibility.md](docs/compatibility.md) lists as stable follows semantic versioning across 1.x.

### Bug Fixes

- **`from_otel` keeps each tool result and error with the call whose ID it carries**, when the same tool is called more than once and an earlier span or ID is missing. Thanks to @DX39062 ([#30](https://github.com/simukappu/agentverify/pull/30)).

### Documentation

- **docs/runtime-verification.md says rules read a trace as complete**: a trace cut before a deadline fails `after`, `eventually`, or `exclusive(require_end=True)`. A pending result is planned for 1.1.

## 1.0.0rc7 (2026-12-25)

### Bug Fixes

- **Replay reports why the model stopped as recorded.** A response cut off at the token limit (`max_tokens`, `length`, `MAX_TOKENS`) replayed as a normal end, for every provider; cassettes now keep `stop_reason`. Older cassettes infer it as before.
- **Anthropic and Gemini replays return the SDK's own types**, not stand-ins without `role` or `model_dump()`, as streamed replays and OpenAI already did.
- **Replay with no cassette file raises `CassetteNotFoundError`**, which names the cassette and is still a `FileNotFoundError`.
- **`from_otel` fills each `ToolCall.result`**, not only the step's `tool_results`, and imports from `agentverify` too.
- **The `cassette` fixture warns when a missing cassette makes real API calls** in the default `AUTO` mode, which can spend provider credits. The docs say to review a cassette before committing it.

## 1.0.0rc6 (2026-12-22)

### Breaking Changes

- **An incomplete token count is `None`**, not the sum of the calls that reported one, in a cassette's or `from_otel`'s `token_usage` and in a step that merges calls. `assert_cost(strict=True)` fails on it. `MockLLM` is unchanged.
- **Live runs write `null` token counts** for a run or a model with a call that reported no usage; `compare` and the `cost` row leave them out.

### Bug Fixes

- **`assert_cost` fails when the reported tokens are over `max_tokens` already**, even if the count is incomplete; `to_dict()` keeps them as `reported_tokens`.
- **`assert_cost` and `assert_latency` reject a limit that is not a finite number** (`ValueError`); a `nan` limit never failed. A `nan` cost or time fails.
- **`agentverify compare` lists what it could not compare**: a test or group in one file only, or with every run skipped.
- **A model's cost is unknown when it is unknown in any run**, in `compare` and in live runs, not the known part.

### Internal

- CI installs the built wheel in a fresh environment and replays an example through it.

## 1.0.0rc5 (2026-12-22)

### Bug Fixes

- **`from_otel` names each step's model and reads its cache tokens**, so `estimate_cost` can price a converted trace; it returned `None`. A cache counted apart from the input is added in. See [docs/live-runs.md](docs/live-runs.md#cost-per-task).
- **`from_strands` no longer counts the cache twice** for providers that fold it into `inputTokens`, deciding as Strands does (`inputTokens + outputTokens == totalTokens`). 1.0.0rc3 always added it.
- **`estimate_cost` returns `None` when a step names its model but has no usage**, instead of a partial sum. A dated model (`gpt-x-2026-11-03`) takes the price of its name.
- **`agentverify compare` says when the runs compared differ**: a test on one side only, a different number of runs, or runs skipped for the budget.
- **Marker limits and prices must be finite numbers**: a `nan` limit never failed, and a prices file took negative, `nan`, or `true` prices.

### Documentation

- The CI workflow in docs/ci.md, and the README, replay with `--cassette-mode=replay`, so a missing cassette fails instead of calling the API.
- The library example requires a book to be renewed at most once (`once_per`); its cost table stands.

### Internal

- CI checks that a release tag names the version in `pyproject.toml`.

## 1.0.0rc4 (2026-12-22)

### Bug Fixes

- **A wrong `group=` or limit in the `agentverify` marker is an error in any session**, not only in live runs, as the docs say.
- **`agentverify compare` says `not in both` when one side has no value** (no price, for one), instead of `no clear change`.

### Documentation

- **The library example's renewal scenarios pass only when the book is renewed.** Its rules held in a run that renewed nothing; the checks now require the outcome, and the cost table is measured again.

## 1.0.0rc3 (2026-12-21)

### Breaking Changes

- **`input_tokens` counts every input token, cached or not.** Anthropic, Bedrock, and Strands counted the cache apart; it is added in now, and its parts are in the new `cache_read_tokens` and `cache_write_tokens`.
- **A cassette's `total_cost_usd` is filled** when it records or runs live and the model has a price, and on replays when a prices setting is given. `assert_cost(max_cost_usd=...)` then checks it.

### Features

- **Cost per task**: what a solved task costs, where the money and time go, and whether a change brought it down. See [docs/live-runs.md](docs/live-runs.md#cost-per-task).
  - Prices come from LiteLLM's table, and a prices file of your own (`agentverify_prices`) overrides it per model. `estimate_cost(result)` prices a result from its steps' new `model`.
  - Live runs record each run's cost, cache tokens, and LLM and tool time; `agentverify(group=...)` groups tests, and the results file gets a `cost` row with the cost per passed run.
  - `agentverify compare BEFORE AFTER` shows the change in pass rate, cost, time, and tokens, with 95% intervals.
  - `agentverify(max_cost_p90=..., max_cost_per_pass=..., max_duration_p90_ms=...)` fail a live test that goes over.

### Internal

- CI tests on Python 3.11 to 3.15 with the current releases of every dependency, in fewer jobs.

## 1.0.0rc2 (2026-12-12)

### Features

- **`assert_that(condition, *, message=None, tag=None, name=None)`** counts a plain condition as an assertion: `ConditionError` outside a live run, a recorded outcome under its `name` during one.
- **`with agentverify.raising():`** makes assertions raise inside the block during a live run, for a helper that acts on an assertion's failure.

## 1.0.0rc1 (2026-12-12)

The first stable release. What 1.x keeps stable, what stays provisional until 1.1, how old cassettes keep replaying, and which Python, pytest, and framework versions are supported is in [docs/compatibility.md](docs/compatibility.md).

### Breaking Changes

- **Python 3.11+ and pytest 8+.** Python 3.10 reached its end of life in October 2026. The 0.x releases keep installing on Python 3.10 and pytest 7.

### Features

- **Development Status: Production/Stable.**
- **`before_write`: a check every cassette goes through before it is written.** Set `agentverify_before_write = "module:function"` for every cassette the fixture writes (`record`, `record-missing`, `record-stale`, live-run samples), or pass `before_write=` to `cassette()`, `LLMCassetteRecorder`, `mutate_cassette`, and `calibrate_judge`: the function gets a copy of the cassette, and raising stops the write, keeping the cassette already there. See [docs/cassettes.md](docs/cassettes.md#checking-a-cassette-before-it-is-written).
- **Tool call times with `replay_tools=False`**: such a recording keeps each call's name, step, and start time (`tool_times`), with no arguments or results, so time rules work on its replay too.
- **`assert_trajectory`, `check_trajectory`, and `rule_coverage` are typed** (`*rules: Rule`, returning `list[Violation]` and `list[RuleCoverage]`), so they pass strict type checkers.

### Documentation

- **[docs/compatibility.md](docs/compatibility.md)**: semantic versioning, the stable and the provisional APIs, deprecation before removal, old cassettes replaying in every 1.x, and the supported versions.

## 0.14.0 (2026-12-12)

The last 0.x release before 1.0: what 1.0 keeps stable is set by it.

### Breaking Changes

- **`from_strands` gives each tool result as the tool's answer**, as a cassette of the same run holds it (a lone JSON block's value, or the text), not the Strands `toolResult` envelope with `toolUseId`, `status`, and `content`. The envelope's status still sets the error flag. A rule on `result.status` now reads the tool's own status, and an assertion on the envelope's keys needs updating. Results are placed by `toolUseId`, so a call with no result holds `None`.
- **`call()` and `event()` take `where=` as a parameter**, so a condition on an attribute named `where` goes in `where={"where": ...}`: `event("move", where={"room": "kitchen"})` now means the attribute `room`, not `where`.

### Features

- **`AGE_AT_MOST` and `Violation` import from `agentverify` too**, and `agentverify.temporal.Pattern` and `Rule` are public types for annotations.
- **Attribute paths reach into lists**: `"result.items[0].status"` (`[-1]` for the last item).
- **`call()` and `event()` take `where=`**, the conditions on dotted paths as a dict (`where={"result.status": "known"}`), which type-checks where `**{...}` does not. A path that cannot be read (`a..b`, `[*]`, which is not supported yet) is a `ValueError` when the rule is written, not when an event reaches it.
- **`rule_coverage(trace, *rules)`** counts the events each rule's patterns matched, and marks the rules that passed without checking anything (`vacuous`).
- **Cassettes keep when each tool call started** (`at` on each `tool_executions` entry). Replay gives it to `ToolCall.at` and to the call's trace event, so `within=` and `AGE_AT_MOST` work on a cassette's run and on live-run samples. Older cassettes replay as before, with no times.

### Bug Fixes

- **`LLMCassetteRecorder(mode="replay")` replays.** The recorder took only a `CassetteMode`; a mode given as its value (as the fixture and `--cassette-mode` take it) was neither replay nor record, so the run called the real API and saved nothing. `on_missing="fallback"` was ignored the same way. Both now take the enum or its value; a text that is no value is a `ValueError`, and anything else a `TypeError`.

### Tests

- **Old cassettes replay**: `tests/test_cassette_compat.py` replays, request by request, one cassette of each format the examples were recorded in since 0.1.0, and checks each reads as it did.

### Documentation

- **Every example is recorded again** on the current SDKs and models. The library renewal example measures how often its no-instructions version keeps each requirement on ten live runs, and records one of the runs that break them.

## 0.13.0 (2026-12-10)

### Features

- **More temporal rules** (`agentverify.temporal`): `never_after(trigger, pattern)` (no tool call once the answer is out), `never_between(open, close, pattern)` (nothing between an expiry and the next confirmation), and `exclusive(start, end, key, require_end=False)` (one run at a time).
- **Comparison and set matchers**: `LT`, `LE`, `GT`, `GE`, and `BETWEEN` compare numbers and times (ISO 8601 text or `datetime`); `ONE_OF` and `NONE_OF` match a value against a list. They work in temporal rules and in `ToolCall` arguments. `AGE_AT_MOST(timedelta)` (`agentverify.temporal`) checks that a time in an event is no older than that at the event, so a rule can catch a stale result.
- **`call()` and `event()` take a matcher as the name** (`call(NONE_OF("a", "b"), caller="Observation")`), and are typed so.
- **`Trace.from_result(result, outputs=True)`** makes each model step's text a `model_output` event (with the step's number of `tool_calls`), before that step's tool calls: `never_after(event("model_output", tool_calls=0), call())` says no tool call after the answer.
- **`Trace.matching(pattern)`** lists the events a `call()` or `event()` pattern matches, to check that a rule had something to check; the docs say how a rule with no event to check passes, and how `eventually` guards it.
- **`check_trajectory(trace, *rules)`** returns the violations without raising, and each `Violation` has the rule's `name=` as `rule_name`.

## 0.12.0 (2026-12-10)

### Features

- **Runtime verification of agent traces**: `assert_trajectory` checks temporal rules (`agentverify.temporal`: `before`, `after`, `never`, `eventually`, `once_per`, with `same=` and `within=`) against a trace: an `ExecutionResult`, or a log of your own read with `from_events` (`Trace`, `Event`). See [docs/runtime-verification.md](docs/runtime-verification.md).
- **`assert_tool_calls_authorized`**: decides each tool call in a trace against Dogwood (or Cedar) policies, the ones a gateway enforces at run time (`pip install "agentverify[dogwood]"`). With `tools=`, a tool with no required argument may be called with none, as in Strands' `DogwoodAuthorization`.

### Documentation

- **A new example, [`strands-library-book-renewal`](examples/strands-library-book-renewal)**: the official Strands Library Book Renewal sample's requirements as temporal rules and its own Cedar policy, on recorded runs of two of its agent versions; the README's Real-World Examples show it with a screenshot.
- **The README is a landing page** (768 → about 440 lines): what agentverify tests, measures, and verifies, with one example each. The assertions move to [docs/assertions.md](docs/assertions.md), building an `ExecutionResult`, the adapters, the providers, and `MockLLM` to [docs/frameworks.md](docs/frameworks.md), and the CI workflow to [docs/ci.md](docs/ci.md).

## 0.11.0 (2026-12-08)

A review of the public API before 1.0. Old names keep working with a `DeprecationWarning`.

### Features

- **Every error, `AgentVerifyError`, and `OnMissingRequest` import from `agentverify`.**
- **`agentverify.faults`** is the public home of the fault rules and changes (`ToolResultMutation`, `set_field`, ...).
- **The measuring APIs are marked provisional until 1.1** in the [API reference](docs/reference.md).
- **`--cassette-mode=record-stale`**: records only the cassettes that are missing, expired, or no longer match (running those tests again to record them), and lists where each re-recorded cassette changed. See [docs/cassettes.md](docs/cassettes.md#re-recording-only-the-stale-cassettes).
- **A budget for live runs**: `--agentverify-max-calls=N` and `--agentverify-max-tokens=N` skip the remaining live runs once the session has used that many LLM calls or tokens. See [docs/live-runs.md](docs/live-runs.md#a-budget-for-live-runs).
- **`agentverify diff` also compares what request matching compares by default**: the model, tool names and schemas, the system prompt, and the user's text, so a prompt change shows without `--all`.

### Documentation

- **A shorter README**: live runs and measuring are one section, right after cassettes; the GitHub Actions example adds a scheduled job that measures the live model with a budget and re-records stale cassettes. Reference details move to the docs: sanitization and async to [docs/cassettes.md](docs/cassettes.md), handoffs to the new [docs/handoffs.md](docs/handoffs.md), and the `from_dict()` keys, allow-list conditions, data-flow rules, `mock_response()`, and `from_otel` to the [API reference](docs/reference.md).

### Deprecations

- `assert_retry_count(max=...)`: use `max_retries=`.
- `cassette_diff(everything=...)`: use `full=`, as the command's `--all`.
- `ToolResultMutation(name=...)`, `ToolResultMutation.name`, and `AppliedMutation.mutation`: use `kind`, as `JudgePair(kind=...)`. The manifest's entries have both `kind` and, for 0.11.x, `mutation`.

### Coming in 1.0

- Python 3.11+ (3.10 reached its end of life in October 2026) and pytest 8+. 0.x releases keep working on Python 3.10 and pytest 7.

## 0.10.0 (2026-12-06)

agentverify now measures what a passing replay hides, as well as testing: live samples with every assertion's pass rate, cassette diffs, faults in tool results, judge calibration, and re-check schedules, with a new `agentverify` command.

### Features

- **Live-run samples**: `--agentverify-runs=K` runs every test that uses `cassette` K times under `--agentverify-live`, and `--agentverify-samples=DIR` saves each run's cassettes there. See [docs/live-runs.md](docs/live-runs.md).
- **Every assertion on every live run**: during a live run, agentverify's assertions record their outcome and the test goes on, and the session's summary lists each one's pass rate. `tag=` labels them; `agentverify(collect=False)` keeps a test's assertions raising.
- **`--agentverify-results=PATH`**: each run and assertion as JSON Lines, with pass rates, Wilson intervals, pass@k, and pass^k.
- **`agentverify diff A B`** (and `cassette_diff`): where two cassettes differ, without running anything and without the values. See [docs/cassettes.md](docs/cassettes.md#comparing-cassettes).
- **Faults with a known answer**: `mutate_cassette` and `cassette(tool_mutations=...)` change tool results by fixed rules (a stale value, a missing field, swapped owners, a shifted time, a repeated event, an error shown as success), in replay or in a live run. See [docs/faults.md](docs/faults.md).
- **`calibrate_judge`**: how well your judge tells broken runs from unbroken ones (false flags, recall, paired discrimination, Cohen's kappa with people), by kind of fault; its calls can be recorded and replayed. See [docs/faults.md](docs/faults.md#calibrating-a-judge).
- **`agentverify power`** (and `detection_power`): from the measured failure rates, how long a schedule of checks (every 30 days with one run, every week with ten, ...) takes to find each failure. See [docs/live-runs.md](docs/live-runs.md#how-often-to-check).
- **Cassettes keep the model version each response named** (for Bedrock, the `modelId` called).

## 0.9.0 (2026-11-06)

### Features

- **`--cassette-mode=record-missing`**: records only the cassettes that do not exist yet and replays the rest.
- **`iter_request_texts`**: every text a request sent the model, with where it sits, for any provider. See [README "Checking What the Model Was Sent"](docs/assertions.md#checking-what-the-model-was-sent).
- **`assert_no_credential_urls`**: fails when a URL sent to the model carries a token, key, or signature. Values are never printed.
- **Cassette drift**: `drift="warn"` or `"fail"` also compares replayed tool results, message roles, and parameters with the recording. Off by default. See [README "Stale Cassette Detection"](README.md#stale-cassette-detection).

### Bug Fixes

- **`--cassette-report` leaves out files that are not cassettes.**
- **Failures point at the test**: pytest no longer shows agentverify's own frames when an assertion or a cassette fails, and `assert_all` indents each failure under its number.

### Documentation

- **A shorter README**: the details move to [docs/cassettes.md](docs/cassettes.md), [docs/tool-results.md](docs/tool-results.md), and the [API reference](docs/reference.md), which indexes every public name.
- **Expiry settings apply through the `cassette` fixture**, not to an `LLMCassetteRecorder` created directly.
- **The Strands example uses `strands.vended_tools.http_request`**, as the official sample now does (strands-agents-tools 0.9 removed its own), on a re-recorded cassette.

## 0.8.0 (2026-10-30)

### Features

- **Cassettes can expire**: replaying a cassette older than `max_age` raises `CassetteExpiredError` (or warns). Set it in `agentverify_cassette_max_age`, `--cassette-max-age`, or `cassette(max_age=...)`. `pytest --cassette-report` lists each cassette's age and model. See [README "Keeping Cassettes Current"](README.md#keeping-cassettes-current).
- **`assert_tool_calls_allowed`**: fails on calls to tools outside an allow list, or with arguments outside a JSON Schema subset. See [README "Allowed Tools"](docs/assertions.md#allowed-tools).
- **`ToolCall.call_id`**: the provider's or framework's id for each tool call, from cassettes, `MockLLM`, the adapters, and `from_otel`. Not compared in assertions.

### Bug Fixes

- **`from_strands` works on real Strands runs**: it takes the `Agent`, since the `AgentResult` has no conversation.
- **Strands structured output works on replay**: the tool behind `structured_output_model` now runs for real.

### Breaking Changes

- **`from_strands(agent_result)` raises `TypeError`**; pass the agent.
- **Generated tool call ids are unique across runs** and appear in `to_dict()`; set fixed ones with `mock_response(tool_calls=[{"id": ...}])`.

## 0.7.1 (2026-10-22)

### Bug Fixes

- **Cassettes read Google ADK handoffs**: `transfer_to_agent(agent_name=...)` names its target in the arguments, and was read as a handoff to an agent called `agent`. A step after a new user turn is also no longer credited to the agent of an earlier turn's handoff.

### Documentation

- **New example: [Google ADK agent team](examples/google-adk-agent-team/)**, the ADK tutorial's weather agent with greeting and farewell sub-agents, on Bedrock through LiteLLM.

## 0.7.0 (2026-10-22)

### Features

- **Tool calls are recorded and replayed**: replay returns each tool's recorded result instead of running the tool. Built in for LangChain / LangGraph, Strands Agents, OpenAI Agents SDK, Pydantic AI, Google ADK, CrewAI, and MCP; `@cassette_tool` covers hand-written tools. A call with no recorded match raises `CassetteToolMismatchError`. See [README "Tool Calls"](README.md#tool-calls).
- **Stale cassettes are caught when the prompt changes**: replay now also compares each tool's schema, the system prompt, and user message text, and shows a diff. pytest lists the stale cassettes and the command to re-record them. `match_ignore` leaves changing text out. See [README "Stale Cassette Detection"](README.md#stale-cassette-detection).
- **`from_otel` builds `ExecutionResult`s from OpenTelemetry traces**, so the assertions run on production and staging runs. Reads the GenAI conventions and OpenInference. See [README "Production Traces"](docs/assertions.md#production-traces).
- **Framework adapters for Pydantic AI, Google ADK, and CrewAI**: `from_pydantic_ai`, `from_google_adk`, `from_crewai`.
- **Concurrent LLM calls are recorded and replayed** (`asyncio.gather`, threads): replay matches each request to its recording, so calls that finish in another order still get their own responses. Async Bedrock clients (`aiobotocore` / `aioboto3`) are recorded too.
- **Live runs judged by pass rate**: `@pytest.mark.agentverify(runs=10, min_pass_rate=0.9)` with `--agentverify-live` runs a test against the live model and passes at the required rate. See [README "Live Runs and Pass Rates"](README.md#live-runs-and-measuring).
- **Streamed responses are recorded and replayed** for every provider, so frameworks that stream by default work without turning streaming off. A cassette recorded either way replays either way.

### Bug Fixes

- **Data-flow assertions work on Anthropic, Bedrock, and Gemini cassettes**: replayed steps carry the tool results from those providers' tool result messages (with their error status on Anthropic and Bedrock), as they did for OpenAI.
- **`CassetteMissingRequestError` says how far the run got**: the request number that ran out and how many responses the cassette or `MockLLM` has ([#3](https://github.com/simukappu/agentverify/issues/3)).
- **Replayed Anthropic tool calls keep their recorded ids**, and calls recorded without one get unique ids instead of reusing `toolu_0`.

### Breaking Changes

- **Replay fails when the system prompt, user message text, or a tool schema differs from the recording.** Re-record stale cassettes, or pass `match_ignore` / `match_requests=False`.
- **Replay no longer runs the tools of cassettes recorded with this version.** Tests that check a tool's side effects need `replay_tools=False`. Cassettes recorded before keep running their tools.

## 0.6.0 (2026-10-21)

### Features

- **Async agents**: the async clients of Anthropic, Gemini, and LiteLLM are recorded and replayed, as OpenAI's already were.
- **OpenAI Responses API** is recorded and replayed, so the OpenAI Agents SDK works on its default model. See [README "OpenAI Responses API"](docs/cassettes.md#openai-responses-api).
- **Multi-agent handoff assertions**: `assert_handoffs`, `assert_no_handoff`, and `assert_step(agent=...)`, via `ExecutionResult.handoffs` and `Step.agent`. See [README "Multi-Agent Handoffs"](docs/assertions.md#multi-agent-handoffs).

### Bug Fixes

- **Multi-turn tool runs replay**: replayed tool calls keep their recorded ids instead of reusing `call_0`, which the OpenAI Agents SDK rejected.
- **Replayed `tool_results` hold only the step's own results**, not every earlier result the next request resends.
- **LiteLLM replay returns `litellm.ModelResponse`**, which the OpenAI Agents SDK's `LitellmModel` requires.
- **Bedrock replay** omits `usage` when none was recorded, instead of returning `None`.

### Breaking Changes

- **`from_openai_agents` includes handoff items** and starts a new step when the acting agent changes, so multi-agent runs gain steps and tool calls.
- **Overlapping LLM calls while recording raise `CassetteUnsupportedCallError`**, since their recorded order varies between runs.

## 0.5.0 (2026-10-18)

### Improvements

- **`contains=` accepts a list** of substrings, and `case_sensitive=False` ignores case, in `assert_final_output`, `assert_step_output`, and `assert_tool_result_matches`. Thanks to @Neohu-ceo ([#4](https://github.com/simukappu/agentverify/pull/4)).

### Bug Fixes

- **Replay no longer reaches the real API.** Calls a cassette cannot replay, such as streaming, the Responses API, embeddings, or async Anthropic and Gemini clients, now raise `CassetteUnsupportedCallError` instead of calling the provider. See [README "Recorded and Unsupported Calls"](docs/cassettes.md#recorded-and-unsupported-calls).
- **Credentials passed as call arguments are redacted from cassettes**, such as `api_key=` or an `x-api-key` header. Default patterns also cover Google, Bedrock, AWS temporary, and GitHub keys. See [README "Cassette Sanitization"](docs/cassettes.md#sanitization).
- **OpenAI Agents SDK tool failures are detected**, so `assert_no_tool_errors` and `assert_tool_invocation_succeeded` no longer pass on them.

### Dependency

- **Python 3.15 and openai 3.x** are tested in CI.

## 0.4.0 (2026-06-19)

### Features

- **Tool result assertions** verify that tool calls actually succeeded, not just that they were made: `assert_tool_invocation_succeeded`, `assert_no_tool_errors`, `assert_tool_result_matches`, and `assert_retry_count`. See [README "Tool Result Assertions"](docs/assertions.md#tool-result-assertions).
- **Per-result error signal on `Step`** via the additive `tool_results_meta` field, populated by the built-in adapters, reconstructed on cassette replay, and settable from custom converters and `step_probe`.

### Bug Fixes

- **Example test suites on Python 3.14**: `pytest examples/<name>/tests` no longer fails with a duplicate `--cassette-mode` registration during collection.

## 0.3.0 (2026-04-26)

### Features

- **Step-level assertions** for agents making multiple LLM calls per run. New `assert_step`, `assert_step_output`, and `assert_step_uses_result_from` verify tool calls, intermediate outputs, and step-to-step data flow. See [README "Step-Level Assertions"](docs/assertions.md#step-level-assertions).
- **`step_probe` context manager** to mark logical step boundaries in agent code, including LLM-free steps like cache hits, state management, and validation. Zero-cost no-op outside of recorder/MockLLM contexts, safe to leave in production code.
- **Data-flow matching** in `assert_step_uses_result_from` tolerates common serialization differences: numeric tool results encoded as strings match their int/float consumers, and multi-line produced strings match consumers that hold them inside a container.
- **`MATCHES(pattern)` regex matcher** for verifying string tool-call arguments against a regex, with the same semantics as `ANY`.
- **`MockLLM` + `mock_response(...)`** replay predefined LLM responses in-memory. Test agent routing without a cassette or real LLM call.
- **`assert_latency(result, max_ms=...)`** enforces response-time SLAs. `ExecutionResult.duration_ms` is captured automatically by the cassette fixture and `MockLLM`.
- **Three new example suites** exercising step-level and data-flow testing on different agent shapes: OpenAI Agents SDK LLM-as-a-Judge, LangGraph multi-agent supervisor, and custom-converter-python-agent. See `examples/`.

### Improvements

- **OpenAI cassette adapter** now also intercepts `AsyncCompletions.create`, so agent frameworks that drive the SDK through `AsyncOpenAI` internally (including the OpenAI Agents SDK) are recorded and replayed transparently.
- **OpenAI cassette adapter** strips `openai.omit` / `openai.NOT_GIVEN` sentinels from `tools`, per-message dicts, and extra parameters before they reach the cassette YAML.
- **OpenAI cassette adapter** handles the `with_raw_response.create` code path used by langchain-openai v1.x, unwrapping `LegacyAPIResponse` on record and re-wrapping the synthesised `ChatCompletion` on replay.
- **Anthropic cassette adapter** flattens SDK content-block objects to plain dicts at record time, so cassettes recorded from ReAct-style agents load cleanly regardless of the installed Anthropic SDK version.

### Dependency

- **Minimum `pytest>=7`** is now declared in the runtime dependency so pip refuses to install on older pytest. CI tests against pytest 7, 8, and 9 majors on Python 3.10-3.14.

### Breaking Changes

- **`ExecutionResult.to_dict()` now emits `steps: [...]`** instead of `tool_calls: [...]`. Read-side assertions and the `ExecutionResult(tool_calls=[...])` constructor are backward compatible; `from_dict()` still accepts the legacy `tool_calls` key on input.

## 0.2.0 (2026-04-18)

### Features

- **Built-in framework adapters** for Strands Agents, LangChain, LangGraph, and OpenAI Agents SDK. Extract `ExecutionResult` directly from agent framework outputs without writing a custom converter (`from_strands`, `from_langchain`, `from_langgraph`, `from_openai_agents`).
- **Cassette request matching** detects stale cassettes by verifying model name and tool names during replay. Enabled by default; raises `CassetteRequestMismatchError` with a clear diff on mismatch.
- **Cassette sanitization** automatically redacts API keys and sensitive data when recording. Built-in patterns cover OpenAI, Anthropic, AWS, and Bearer tokens; extendable with custom `SanitizePattern` objects.
- **Strands Weather Forecaster example**: End-to-end example testing the official Strands sample with a pre-recorded Bedrock cassette.

## 0.1.0 (2026-04-16)

Initial release.

### Features

- **Tool call assertions**: `assert_tool_calls` with EXACT, IN_ORDER, and ANY_ORDER modes; `ANY` wildcard and `partial_args` for flexible argument matching.
- **Cost budget assertions**: `assert_cost` enforces `max_tokens` and `max_cost_usd` limits.
- **Safety guardrails**: `assert_no_tool_call` detects forbidden tool invocations.
- **Final output assertions**: `assert_final_output` with `contains`, `equals`, and `matches` (regex).
- **Batch assertions**: `assert_all` collects all failures without stopping at the first.
- **LLM Cassette Record & Replay**: VCR-style recording of LLM API calls for deterministic CI testing. Human-readable YAML / JSON cassettes that you commit to git.
- **5 LLM provider adapters**: OpenAI, Amazon Bedrock, Google Gemini, Anthropic, LiteLLM.
- **pytest plugin**: Auto-registers on install, provides the `cassette` fixture and `@pytest.mark.agentverify` marker.
- **Structured error messages**: Clear diffs with mismatch position highlighting.
