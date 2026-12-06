# Live Runs in Detail

The details behind [Live Runs and Pass Rates](../README.md#live-runs-and-pass-rates) in the README.

A replayed cassette passing says that one recorded run passed its assertions. Each re-recording draws one more run from the model. Live runs draw several at once, and keep what they saw.

## Which Tests Run Live

Under `--agentverify-live`:

- A test marked `@pytest.mark.agentverify(runs=N, min_pass_rate=R)` runs N times and passes when at least R of the runs pass.
- With `--agentverify-runs=K`, every other test that uses the `cassette` fixture runs K times too. A marker's `runs=` wins over K; a marker with only `min_pass_rate=` gives the rate. Without a marker the rate is 1.0.
- Tests that use no `cassette` run once, as usual.

`--agentverify-runs`, `--agentverify-samples`, and `--agentverify-results` need `--agentverify-live`.

## Every Assertion on Every Run

During a live run, agentverify's `assert_*` functions do not stop the test at the first failure. Each records whether it passed and the test goes on; the run fails at the end if any of them failed, with each failure on the run's line. Outside a live run they raise as usual.

- An assertion is known by its function and its place in the test: `assert_final_output#2` is the test's second `assert_final_output`.
- `tag=` labels it for the results (any text, such as `"outer"` for tool calls, arguments, and policies, or `"content"` for the wording of the answer). Every `assert_*` takes it; it does nothing outside a live run.
- `assert_all` is not counted itself; each assertion inside it is.
- Plain `assert` statements and other exceptions still stop the run there.

## Samples

`--agentverify-samples=DIR` saves each run's cassettes as `DIR/<cassette path from the rootdir>.sample-<run>.yaml` (`.json` for a JSON cassette). The cassettes in `cassettes/` are never written. Samples go through the same sanitization as a recording, and failed runs are saved too. Use a new `DIR` for each session to keep them apart.

A sample's `metadata.sample` holds the run, the test, and the run's input and output tokens and time. Every cassette, sample or not, keeps the model version each response named (`response.model`). OpenAI, Anthropic, Gemini, and LiteLLM name it in the response; for Bedrock Converse it is the `modelId` of the call, which names a version unless it is an alias or an inference profile.

## The Results File

`--agentverify-results=PATH` writes JSON Lines at the end of the session (under pytest-xdist too):

| `type` | Fields |
|---|---|
| `run` | `test`, `run`, `outcome` (`passed` / `failed` / `skipped`), `error` (the first line of each failure), `models` (requested), `response_models` (answered), `input_tokens`, `output_tokens`, `duration_ms`, `samples` |
| `assert` | `test`, `run`, `assertion`, `tag`, `passed`, `error` |
| `summary` | `test`, `assertion` (`null` for the test as a whole), `tag`, `passed`, `runs`, `rate`, `wilson_low` / `wilson_high` (the 95% Wilson interval), `pass_at_k` and `pass_hat_k` |

`pass_at_k[k]` estimates the chance that at least one of k runs passes and `pass_hat_k[k]` that all k pass, for every k up to the number of runs (the unbiased estimates from c passes in n runs: 1 − C(n−c, k)/C(n, k) and C(c, k)/C(n, k)). A test's summary counts its runs that did not skip; an assertion's counts the runs that reached it.
