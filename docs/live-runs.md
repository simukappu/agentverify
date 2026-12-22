# Live Runs in Detail

The details behind [Live Runs and Measuring](../README.md#live-runs-and-measuring) in the README.

A replayed cassette passing says that one recorded run passed its assertions. Each re-recording draws one more run from the model. Live runs draw several at once, and keep what they saw.

## Which Tests Run Live

Under `--agentverify-live`:

- A test marked `@pytest.mark.agentverify(runs=N, min_pass_rate=R)` runs N times and passes when at least R of the runs pass.
- With `--agentverify-runs=K`, every other test that uses the `cassette` fixture runs K times too. A marker's `runs=` wins over K; a marker with only `min_pass_rate=` gives the rate. Without a marker the rate is 1.0.
- Tests that use no `cassette` run once, as usual.

`--agentverify-runs`, `--agentverify-max-calls`, `--agentverify-max-tokens`, `--agentverify-samples`, and `--agentverify-results` need `--agentverify-live`.

## Cost per Task

On a fixed set of tasks: what does a solved task cost, where do the money and the time go, and did a change bring the cost down without bringing the pass rate down with it? The tasks are your tests; tests of the same difficulty can share a group:

```python
@pytest.mark.agentverify(runs=10, group="renewal")
def test_renews_a_book(cassette):
    ...
```

```bash
pytest --agentverify-live --agentverify-results=before.jsonl
# change the prompt, the model, or a tool, then
pytest --agentverify-live --agentverify-results=after.jsonl
agentverify compare before.jsonl after.jsonl --by group
```

```
renewal  (50 runs -> 50 runs)
  pass rate                      98% -> 68%             -30% [-44%, -18%]           lower
  cost per run (USD)         0.00073 -> 0.00018     -0.00055 [-0.00066, -0.00044]   lower
  cost per pass (USD)        0.00074 -> 0.00026     -0.00048 [-0.00061, -0.00034]   lower
  time per run (ms)            3,763 -> 3,303           -460 [-1,001, +88]          no clear change
  LLM time per run (ms)        3,684 -> 3,238           -446 [-1,001, +74]          no clear change
  tool time per run (ms)           3 -> 3                 -1 [-2, +0]               no clear change
  tokens per run               5,032 -> 4,041           -991 [-1,926, +22]          no clear change
  cost per run by model (USD): us.anthropic.claude-haiku-5-5 0.00073 -> -; us.amazon.nova-micro-v1:0 - -> 0.00018
```

That is the [library example](../examples/strands-library-book-renewal/README.md#cost-per-renewal) moving from Claude Haiku 5.5 to Amazon Nova Micro: the cost per pass went down, and so did the pass rate. Both show, so the trade-off is a decision you make, not one you miss.

- **Cost.** Each run's cost is priced call by call, with the cache read and written at its own rates (`TokenUsage.cache_read_tokens`, `cache_write_tokens`).
  - Prices come from the table LiteLLM publishes with its package when LiteLLM is installed (`agentverify[litellm]`), read from disk, never from the network.
  - A prices file of your own overrides it model by model, for discounts, regions, and contracts: `agentverify_prices = "prices.toml"` in the pytest settings, or `--agentverify-prices=prices.toml`. It holds USD per 1M tokens, `[models."<model id>"]` with `input`, `output`, and optionally `cache_read`, `cache_write`; `"none"` turns pricing off.
  - A model with no price leaves the run's cost empty, and the summary names it.
  - A cassette's `ExecutionResult.total_cost_usd` is filled too: always when it records or runs live, and on replays only when a prices setting is given, so that a replay's cost does not change with what is installed. `assert_cost(max_cost_usd=...)` then checks it.
  - `estimate_cost(result)` prices an `ExecutionResult` from its steps' `model` and `token_usage`: a cassette's, `from_otel`'s (the model from `gen_ai.response.model`, else `gen_ai.request.model`: give a prices file the one that answered if it has no price; the cache counts are read as the GenAI conventions say, inside the input count, unless a larger cache or a total shows they were counted apart), or one you build. The framework adapters do not name the model yet. A step that names its model but has no token usage makes the cost unknown (`None`), not a partial sum; for a cassette's result, use its `total_cost_usd`, priced call by call.
- **Per task.** The [results file](#the-results-file) has a `cost` row for each test and each group: the mean, p50, p90, and max of the cost, tokens, and time per run, and **the cost per passed run** (the total cost over the passed runs: a failed run costs money too). The end of the session prints a line for each: `cost per run p50 $0.0104 p90 $0.0131 · per pass $0.0131 · time p50 6.1s (LLM 5.2s, tools 0.7s)`.
- **Where it goes.** Each run row splits the cost and tokens by model, and the time between LLM calls and tool calls (cassettes keep how long each took, `elapsed_ms`).
- **Did it go down.** `agentverify compare` takes two results files and, per test (or `--by group`), shows how each measure changed, with a 95% interval from resampling the runs (a fixed seed: the same files give the same output), and whether it is lower, higher, or no clear change (`not in both` when one side has no value, such as no price). A cost drop that came with a pass-rate drop shows as both. It notes when the two files used different prices, and when the runs compared differ: a test on one side only, a test's number of runs, or runs skipped for the budget, any of which can move a group's rate with nothing else changed. A test or group in one file only is listed after the comparisons, and a model's cost is unknown when it is unknown in any run.
- **Limits.** `@pytest.mark.agentverify(runs=10, max_cost_per_pass=0.02, max_cost_p90=0.03, max_duration_p90_ms=15000)` fails the test after its live runs when a measure is over its limit, or cannot be checked (no price, no passed run). Outside a live session the limits do nothing, but a wrong `group=` or limit is an error in any session.

agentverify runs the same tasks under the same conditions and compares. Storing runs over time, dashboards, and watching production traffic are what observability tools do; their traces can still come in through `from_otel` and go through `estimate_cost` and the same assertions.

## A Budget for Live Runs

`--agentverify-max-calls=N` and `--agentverify-max-tokens=N` cap what a session's live runs may use: LLM calls, or input and output tokens, counted from what the live runs' cassettes record. A call that reported no usage adds no tokens, so with such calls the session can use more than `--agentverify-max-tokens`; `--agentverify-max-calls` counts every call. Once the budget is spent, the remaining runs do not start: they are skipped, the summary says why, and the results file has them as `skipped` runs with the reason in `error`, outside the pass rates. A test none of whose runs started is reported as skipped.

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
| `run` | `test`, `group`, `run`, `outcome` (`passed` / `failed` / `skipped`), `error` (the first line of each failure), `models` (requested), `response_models` (answered), `input_tokens` (cached included), `output_tokens`, `cache_read_tokens`, `cache_write_tokens` (each `null` when a call reported no usage), `cost_usd` (`null` without a price and a usage for every call), `unpriced`, `llm_calls`, `tool_calls`, `duration_ms`, `llm_ms`, `tool_ms`, `by_model` (calls, tokens, and cost per model), `samples` |
| `assert` | `test`, `run`, `assertion`, `tag`, `passed`, `error` |
| `summary` | `test`, `assertion` (`null` for the test as a whole), `tag`, `passed`, `runs`, `rate`, `wilson_low` / `wilson_high` (the 95% Wilson interval), `pass_at_k` and `pass_hat_k` |
| `cost` | `test` or `group`, `runs`, `passed`, `prices` (where they came from), `cost_usd`, `tokens`, `duration_ms`, `llm_ms`, `tool_ms` (each `mean` / `p50` / `p90` / `max` / `total`), `cost_per_pass`, `by_model`, `unpriced` |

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
