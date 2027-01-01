# Cassettes in Detail

The details behind [Record & Replay with Cassettes](../README.md#record--replay-with-cassettes) in the README.

## Recorded and Unsupported Calls

Cassettes record chat calls, streamed or not, sync or async: OpenAI `chat.completions.create` and `responses.create` (and their `stream()` helpers), Anthropic `messages.create` and `messages.stream()`, Gemini `models.generate_content` and `generate_content_stream`, Bedrock `Converse` and `ConverseStream`, and LiteLLM `completion` / `acompletion`. Inside a cassette or `MockLLM`, other LLM calls are handled as follows.

Replay returns each SDK's own response types (an Anthropic `Message`, an OpenAI `ChatCompletion` or `Response`, a Gemini `GenerateContentResponse`, a Bedrock response dict), with the text, the tool calls and their ids, the usage, and why the model stopped as recorded (`stop_reason` in the cassette, from 1.0): a response cut off at the token limit (`max_tokens`, `length`, `MAX_TOKENS`, an incomplete Responses API response) replays as cut off. A cassette recorded earlier infers the stop reason from whether there were tool calls. Replay mode with no cassette file raises `CassetteNotFoundError`, a `FileNotFoundError` that names it.

These raise `CassetteUnsupportedCallError`:
- Other streaming calls (OpenAI `responses.connect()` WebSocket sessions, Anthropic `messages.stream(output_format=...)`, Bedrock `InvokeModelWithResponseStream`, ...), in record and replay mode.
- In replay mode, every other request through an OpenAI, Anthropic, or Gemini SDK client (`parse()`, embeddings, beta resources, ...), Bedrock operations that generate (`InvokeModel`, `InvokeAgent`, `RetrieveAndGenerate`, ...), and LiteLLM `text_completion` and `responses`.

These reach the real API:
- In record mode, those other requests. `parse()`, the Bedrock operations, and the LiteLLM calls warn that the cassette will not contain them; embeddings, beta resources, and WebSocket APIs do not. Replay then fails at that call.
- With no cassette file (`AUTO` passthrough), every call. Nothing is saved.

A cassette records and replays the calls of its own `provider`: on replay, a call through another provider's SDK is not intercepted and goes to that API if its key is set (blocking every SDK on replay is planned for 1.1). Record each client with its own cassette.

OpenAI models on Amazon Bedrock can be reached three ways; record each with the provider that owns the client:

| Route | Cassette provider |
|---|---|
| boto3 `bedrock-runtime` `converse` | `"bedrock"` |
| OpenAI SDK with `base_url="https://bedrock-runtime.<region>.amazonaws.com/openai/v1"` (`chat.completions.create`, `responses.create`) | `"openai"` |
| boto3 `invoke_model` | not recorded; raises in replay mode |

## Streaming

A streamed call is stored as the same response as a non-streamed one, so a cassette recorded either way replays either way. Frameworks that stream by default (Strands' `BedrockModel`, `Runner.run_streamed` in the OpenAI Agents SDK, LangChain's `stream()`) need no change. Replay yields the text in one chunk and each tool call in one chunk, not in the recorded chunk sizes. A stream the agent stops reading early is recorded with what it read.

## OpenAI Responses API

`responses.create` is recorded in the same `provider="openai"` cassette as Chat Completions, including the `with_raw_response` path that langchain-openai uses. The OpenAI Agents SDK uses it by default. Tool results sent back as `function_call_output` items become the step's `tool_results`, so `assert_step_uses_result_from` works the same way. Only function tools are recorded: a response with a client-executed computer, shell, apply-patch, or custom tool call raises `CassetteUnsupportedCallError`.

With `previous_response_id` or `conversation`, the API keeps earlier turns on the server and each request carries only the new input. The cassette then misses those turns, and agentverify warns. Pass `store=False` and send the full input instead.

## Async and Concurrent Calls

The cassette is a plain context manager, so it works around `await` calls too, in a sync test that runs the agent with `asyncio.run()` or inside your own async test:

```python
def test_async_agent(cassette):
    async def main():
        with cassette("judge.yaml", provider="openai") as rec:
            await run_agent("A detective story in space.")
        return rec.to_execution_result()

    result = asyncio.run(main())
    assert_final_output(result, contains="detective")
```

Async clients of OpenAI, Anthropic, Gemini, LiteLLM, and Bedrock (`aiobotocore` / `aioboto3`) are recorded and replayed. agentverify does not depend on `pytest-asyncio` or `anyio`; use whichever you already have, or `asyncio.run()` in a sync test.

Calls may overlap (`asyncio.gather`, threads). Replay matches each request to its recording on the model, tool names, system prompt, user text, and history length, so calls that finish in another order than when recorded still get their own responses; requests identical in all of these replay in recorded order. Concurrent agents keep their own `step_probe` steps and tool results.

## Tool Replay

- Tools are recorded through LangChain / LangGraph, Strands Agents, OpenAI Agents SDK, Pydantic AI, Google ADK, CrewAI, and MCP's `ClientSession.call_tool`, including agents created before the cassette. For a hand-written agent, decorate the tool function with `@cassette_tool`.
- Calls match on the tool name and arguments, in any order. A call with no recorded match raises `CassetteToolMismatchError`, and fails the test when the cassette closes, even if the framework passed the error to the model.
- A tool error replays as it was recorded: the error result the framework made of it, or the same exception type and message (`agentverify.cassette.tools.ReplayedToolError` when the type cannot be rebuilt from its message, or its module is not imported when the call replays: a cassette never makes agentverify import a module).
- Some calls run for real on replay too. Results that do not survive YAML (a LangGraph `Command`, binary content), CrewAI tools with `result_as_answer`, and LangGraph interrupts are marked `run_on_replay` in the cassette. Tools that steer the run (Google ADK `transfer_to_agent` / `exit_loop`, Strands `handoff_to_agent`) and the tool behind Strands' `structured_output_model` are not recorded at all.
- A replayed tool that called the LLM while recording (an agent used as a tool) skips those LLM calls on replay, so the outer agent's calls stay in step.
- Replay returns the recorded result only. What a tool does to the agent's own state is not replayed: Google ADK `tool_context.state`, Pydantic AI `deps`, an OpenAI Agents SDK context object, or anything else the tool changes in the process. LangChain tool callbacks (`on_tool_start` / `on_tool_end`) do not fire for a replayed call either. Pass `replay_tools=False` when a test depends on these.
- MCP servers still start on replay, since the agent lists their tools.
- Cassettes recorded before 0.7.0 have no `tool_executions`, and their tools run for real.
- Each recorded tool call keeps when it started (`at`, UTC ISO 8601; from 0.14.0) and how long it took (`elapsed_ms`, from 1.0), as each LLM call keeps its `elapsed_ms`. With `replay_tools=False`, the cassette keeps only each call's name, step, start time, and duration (`tool_times`, from 1.0), while the tools run for real on replay. Replay gives the start time to `ToolCall.at` and to the call's trace event, so time rules (`within=`, `AGE_AT_MOST`) work on a cassette's run and on live-run samples. Calls recorded earlier, and framework adapters, have no time.

## Sanitization

Cassettes are sanitized by default when recording. Sanitizing redacts credentials, not content: a cassette holds the prompts, responses, and tool results as they were, so review it before committing it, and use [`before_write`](#checking-a-cassette-before-it-is-written) to stop a write that holds what must not be committed. Before saving, agentverify redacts:

- values that match a built-in key pattern, anywhere in the cassette
- call arguments and headers under a credential key, whatever their format: `api_key`, `authorization`, `proxy-authorization`, `x-api-key`, `cookie`, `passwd`, `oci_key`, and names ending in `token`, `secret`, `secret_access_key`, `password`, and similar (for example in `extra_headers`)
- in call arguments, a password in a URL (`api_base="https://user:...@proxy"`), and credential query values in a URL or a query dict (`?code=`, `extra_query={"sig": ...}`, the names `assert_no_credential_urls` checks)

Built-in patterns (`DEFAULT_PATTERNS`) cover OpenAI and Anthropic API keys (`sk-...`, `sk-ant-...`), AWS access keys (`AKIA...`, `ASIA...`), Amazon Bedrock API keys (`ABSK...`, `bedrock-api-key-...`), Google API keys (`AIza...`), GitHub tokens (`ghp_...`, `github_pat_...`), Bearer tokens (in any case), and PEM private keys.

A custom list replaces the built-in patterns, so extend `DEFAULT_PATTERNS` to keep them. Credential keys in call arguments are redacted either way:

```python
from agentverify import DEFAULT_PATTERNS, SanitizePattern

custom_patterns = [
    *DEFAULT_PATTERNS,
    SanitizePattern(name="internal_token", pattern=r"tok-[a-f0-9]{32}", replacement="tok-***REDACTED***"),
]

with cassette("test.yaml", provider="openai", sanitize=custom_patterns) as rec:
    run_my_agent("Do something")
```

`sanitize=False` turns sanitization off (not recommended). Request matching and drift compare the request sanitized the same way.

A cassette is data, read with bounded work: replay never imports a module a cassette names, and a YAML cassette is refused, before any value is built, when its aliases expand past ten million values, it nests deeper than 256, it refers to itself, or it uses merge keys, `!!pairs`, or `!!omap`. Review a cassette from someone else as you would code all the same: it decides what the agent under test is told.

### Checking a Cassette Before It Is Written

Sanitizing redacts by pattern. A project with its own rules for what may be saved (names of people, values a person approved) can check every cassette before it is written:

```toml
# pyproject.toml
[tool.pytest.ini_options]
agentverify_before_write = "myproject.privacy:check_cassette"   # module:function
```

```python
def check_cassette(document: dict) -> None:
    if find_personal_data(document):
        raise ValueError("this cassette holds personal data; not saving it")
```

The function gets a copy of the cassette as it will be written (after sanitizing). If it raises, nothing is written, the cassette already there (if any) stays, and the test fails with the function's own exception (or with its own failure, when the test had already failed). The setting applies to every cassette the `cassette` fixture writes: `record`, `record-missing`, `record-stale`, and live-run samples; it is imported at the first write, so a replay never imports it. `cassette(before_write=...)` sets the check for one cassette, and `before_write=None` turns it off there. Code outside pytest passes it itself: `LLMCassetteRecorder(before_write=...)`, `mutate_cassette(..., before_write=...)`, and `calibrate_judge(..., before_write=...)` for the judge's cassettes.

## Request Matching

Each replayed request is compared with the recorded one:
- **Model name** (an empty model on either side skips the check)
- **Tool names**, and each tool's **parameter schema** (a request with no tools on either side skips the check)
- **System prompt**: system and developer messages, and the providers' `system` / `instructions` parameters
- **User message text**. Tool results in their own messages or blocks are not compared, since a tool running for real may return something new.

A field the cassette did not record (no system prompt, or a cassette from an older version) is not compared. The request is sanitized like the cassette before comparing. A difference raises `CassetteRequestMismatchError` with a diff, and fails the test when the cassette closes even if the agent's framework caught it.

## Drift

Request matching leaves tool results alone. Drift compares the rest: tool results (key by key, when they are JSON, so a new `null` counts), the number and roles of the messages, and the provider's other parameters.

- `off` (default), `warn`, or `fail`, from the `agentverify_cassette_drift` setting, `--cassette-drift`, or `cassette(drift=...)` (the later ones win). It also applies with `match_requests=False`.
- `warn` adds the cassette and the places that differ (never the values) to the stale list at the end of the run; `fail` raises `CassetteDriftError`.
- `drift_ignore` takes globs over the places as `iter_request_texts` names them (`request[*].message[*].tool_result[*].now`), with or without the `(role)` and `(tool)` parts. `match_ignore` applies too.
- It is off by default because a tool that runs for real may return something new on every run.

## Re-Recording Only the Stale Cassettes

`--cassette-mode=record-stale` (`cassette(mode="record-stale")`, `CassetteMode.RECORD_STALE`) suits a scheduled re-recording:

- A cassette that does not exist is recorded, as with `record-missing`.
- A cassette past its `max_age` is recorded from the start, without replaying it.
- The others replay. When a replay finds that a cassette no longer fits (a [request mismatch](#request-matching), [drift](#drift) with `drift="fail"`, more LLM calls than were recorded, or a tool call with no recording), the test runs once more with those cassettes recorded, and only that run is reported. The first run calls no model.
- A recording cut short by an error is not saved, and the old cassette stays.
- The end of the session lists the new cassettes, and each re-recorded cassette with the places that changed (what `agentverify diff` shows by default, never the values), to review before committing.

Which tests run again: only a test that uses the `cassette` fixture, failed, and had a replay find a stale cassette, and only once. A test without a cassette, or one that failed for another reason, is reported as it ran. Because agentverify runs the cassette tests itself in this mode, pytest-rerunfailures' `--reruns` does not apply to them (pytest warns when both are given), and the code of a re-run test, outside its cassettes too, runs twice.

Recording runs the real tools, as `record` does. Only `--cassette-mode=record-stale` runs a test again; `cassette(mode="record-stale")` records missing and expired cassettes, but a cassette that no longer fits fails as in replay. A `mode=` passed to `cassette(...)` wins over the option. The listed places leave out what the cassette's `match_ignore` leaves out.

## Comparing Cassettes

`agentverify diff A B` compares two cassettes without running anything: a recording and a live-run sample, two samples, or last week's recording and this week's. It prints the places where B differs from A, never the values, and exits with status 1 when they differ.

```bash
agentverify diff tests/cassettes/weather.yaml samples/2026-12-07/tests/test_weather/test_weather/weather.sample-3.yaml
agentverify diff --all --ignore 'request[*].message[*].tool_result[*].now' a.yaml b.yaml
```

- By default it compares what [request matching](#request-matching) compares (the model, tool names and schemas, the system prompt, the user's text: what makes a cassette need re-recording) and what [drift](#drift) compares (tool results, the number and roles of the messages, the provider's other parameters), and the number of interactions.
- `--all` adds the rest of each request (the model's earlier answers in the history) and each response: its text, tool calls, and model version (`response[2].text`, `response[0].tool_call[0](get_weather).arguments.city`, `response[0].model`).
- `--ignore` takes the same globs as `drift_ignore`, and may be repeated. A recorder's `match_ignore` is not known here: leave such places out with `--ignore`.
- In Python: `cassette_diff(a, b, ignore=None, full=False)` returns the list of places.

## Expiry and the Cassette Report

- Replaying a cassette recorded longer ago than `max_age` raises `CassetteExpiredError` before the agent runs (`on_expired="warn"` or `--cassette-expired=warn` only warns), and the cassette joins the stale list.
- The age comes from the cassette's `metadata.recorded_at`; a value without a time zone is UTC, and a cassette without one counts as expired.
- The limit comes from `agentverify_cassette_max_age`, `--cassette-max-age`, or `cassette(max_age=...)` (the later ones win). The setting and the option apply to cassettes opened with the `cassette` fixture; an `LLMCassetteRecorder` you create yourself checks only the `max_age` you pass it.
- `pytest --cassette-report` runs no tests and lists the cassettes in the `cassettes/` directory next to each collected test file (not a custom `cassette_dir`): when and with which model each was recorded, and whether it is past the suite or run limit (not a `max_age=` passed to one cassette). Files there that are not cassettes are left out. It needs a run without pytest-xdist workers (`-p no:xdist`).

## Checking What the Model Was Sent

`iter_request_texts` reads a cassette path, an `LLMCassetteRecorder` or `MockLLM` after the run, or one `NormalizedRequest`. `where` reads like `request[0].system`, `request[0].message[2](assistant).tool_call[0](get_weather).arguments.city`, `request[0].message[3](tool).tool_result[0](get_weather).temp`, `request[0].tool[get_weather].schema.properties.unit.enum[1]`, or `request[0].parameters.temperature`.

- Messages carry their role, so `(assistant)` picks out the model's own answers; tool results carry the tool's name.
- JSON tool arguments and results are read key by key, and numbers and booleans come as text.
- Provider ids (`toolUseId`, `tool_call_id`), reasoning signatures, and embedded images or files are left out of the provider's envelope; inside tool arguments, results, and schemas every key is kept.
- A saved cassette holds the sanitized request; while recording, the recorder keeps the request as sent.

`assert_no_credential_urls` searches every one of those texts. A URL fails when a query or fragment name is in `agentverify.credentials.CREDENTIAL_QUERY_NAMES` (`token`, `access_token`, `security_token`, `api_key`, `key`, `secret`, `password`, `sig`, `signature`, the AWS and Google signature names, and more) or a JWT sits in its path, query, or fragment. HTML entities such as `&amp;` are decoded first. `extra_patterns` adds regular expressions (`r"[?&]code="` for OAuth codes) and `ignore` drops default names (`key` gives false alarms on APIs that use it for ordinary values). The error lists where each URL was, its host, and why, never the values.
