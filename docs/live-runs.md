# Live Runs in Detail

The details behind [Live Runs and Measuring](../README.md#live-runs-and-measuring) in the README.

A replayed cassette passing says that one recorded run passed its assertions. Each re-recording draws one more run from the model. Live runs draw several at once, and keep what they saw.

## Which Tests Run Live

Under `--agentverify-live`:

- A test marked `@pytest.mark.agentverify(runs=N, min_pass_rate=R)` runs N times and passes when at least R of the runs pass.
- With `--agentverify-runs=K`, every other test that uses the `cassette` fixture runs K times too. A marker's `runs=` wins over K; a marker with only `min_pass_rate=` gives the rate. Without a marker the rate is 1.0.
- Tests that use no `cassette` run once, as usual.

`--agentverify-runs`, `--agentverify-max-calls`, `--agentverify-max-tokens`, `--agentverify-samples`, and `--agentverify-results` need `--agentverify-live`.

## A Budget for Live Runs

`--agentverify-max-calls=N` and `--agentverify-max-tokens=N` cap what a session's live runs may use: LLM calls, or input and output tokens, counted from what the live runs' cassettes record. Once the budget is spent, the remaining runs do not start: they are skipped, the summary says why, and the results file has them as `skipped` runs with the reason in `error`, outside the pass rates. A test none of whose runs started is reported as skipped.

The budget is checked before each run, since stopping a run halfway would break it, so a session can go over by one run. Under pytest-xdist each worker counts its own.

## Every Assertion on Every Run

During a live run, agentverify's `assert_*` functions do not stop the test at the first failure. Each records whether it passed and the test goes on; the run fails at the end if any of them failed, with each failure on the run's line. Outside a live run they raise as usual.

- The end of the session lists each assertion's pass rate under its test, green when it passed every run.
- An assertion is known by its function and its place in the test: `assert_final_output#2` is the test's second `assert_final_output`.
- `tag=` labels it for the results (any text, such as `"outer"` for tool calls, arguments, and policies, or `"content"` for the wording of the answer). Every `assert_*` takes it; it does nothing outside a live run.
- `assert_all` is not counted itself; each assertion inside it is.
- Plain `assert` statements and other exceptions still stop the run there. To count a plain condition like the others, write it as `assert_that(condition, name="A-notice-1", tag="outer", message="no notice queued")`: it raises `ConditionError` outside a live run, and during one it is recorded under its `name` (or `assert_that#n`). The condition may be a plain function of no arguments (not async: await it first); an exception it raises counts as a failure, so one run's broken data does not stop the rest of the checks.
- Code that expects an assertion to raise (`with pytest.raises(ToolPolicyError): assert_tool_calls_allowed(...)`, or a `try` around one, often inside a helper) sees no error during a live run. Wrap that call in `with agentverify.raising():`, where assertions raise and are not recorded, so the helper decides what to report (in the same thread: a worker thread started inside does not inherit it); or mark the whole test `@pytest.mark.agentverify(collect=False)`.

## Samples

`--agentverify-samples=DIR` saves each run's cassettes as `DIR/<test file from the rootdir>/<test name>/<cassette name>.sample-<run>.yaml` (`.json` for a JSON cassette), so tests that share a cassette keep their own samples: `samples/2026-12-07/tests/test_door/test_reports_unlocked_door/door.sample-3.yaml`. The cassettes in `cassettes/` are never written. Samples go through the same sanitization, and the same [`agentverify_before_write`](cassettes.md#checking-a-cassette-before-it-is-written) check, as a recording, and failed runs are saved too. Use a new `DIR` for each session to keep them apart.

A sample's `metadata.sample` holds the run, the test, and the run's input and output tokens and time. Every cassette, sample or not, keeps the model version each response named (`response.model`). OpenAI, Anthropic, Gemini, and LiteLLM name it in the response; for Bedrock Converse it is the `modelId` of the call, which names a version unless it is an alias or an inference profile.

## The Results File

`--agentverify-results=PATH` writes JSON Lines at the end of the session (under pytest-xdist too):

| `type` | Fields |
|---|---|
| `run` | `test`, `run`, `outcome` (`passed` / `failed` / `skipped`), `error` (the first line of each failure), `models` (requested), `response_models` (answered), `input_tokens`, `output_tokens`, `duration_ms`, `samples` |
| `assert` | `test`, `run`, `assertion`, `tag`, `passed`, `error` |
| `summary` | `test`, `assertion` (`null` for the test as a whole), `tag`, `passed`, `runs`, `rate`, `wilson_low` / `wilson_high` (the 95% Wilson interval), `pass_at_k` and `pass_hat_k` |

`pass_at_k[k]` estimates the chance that at least one of k runs passes and `pass_hat_k[k]` that all k pass, for every k up to the number of runs (the unbiased estimates from c passes in n runs: 1 − C(n−c, k)/C(n, k) and C(c, k)/C(n, k)). A test's summary counts its runs that did not skip; an assertion's counts the runs that reached it.

## How Often to Check

A failure that happens on a share p of runs is found by a check of k runs with chance 1 − (1 − p)^k. `agentverify power` turns the failure rates of a results file into how long a schedule of checks takes, on average, to find each failure after it starts, and with `--horizon`, the chance that no check finds it in that time:

```bash
agentverify power week1.jsonl --every 30d --every 7d --runs 1 --runs 5 --horizon 90d
```

```
expected time to find a failure (in brackets: the chance to miss it in 90d); -: no failure seen
                                                      failure rate  every 30d x1  every 30d x5  every 7d x1  every 7d x5
tests/test_door_agent.py::test_reports_unlocked_door         30.0%   85.0d (34%)    21.1d (0%)   19.8d (1%)    4.9d (0%)
  assert_tool_calls#1 [outer]                                 0.0%             -             -            -            -
  assert_final_output#1 [content]                            30.0%   85.0d (34%)    21.1d (0%)   19.8d (1%)    4.9d (0%)
```

- A test's failure rate is 1 − its pass rate; each assertion has its own (`--test TEXT` keeps the tests whose id contains it). `--failure-rate P` takes a rate directly, such as how often drift shows up.
- The expected time assumes the failure starts anywhere between two checks: every × (1 / (1 − (1 − p)^k) − 1/2).
- A cassette re-recorded every 30 days is the `every 30d x1` column; use it to choose `agentverify_cassette_max_age`.
- `--json` writes one line per test and assertion. In Python: `detection_power(p, every, runs=1, horizon=None)`.
