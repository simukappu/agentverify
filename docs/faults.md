# Faults in Tool Results

A judge model's accuracy can only be measured on runs whose right answer is known. agentverify makes such runs from your own cassettes: it changes the tool results by fixed rules, so you know which runs are broken and how.

```python
from datetime import timedelta
from agentverify import ToolResultMutation, mutate_cassette
from agentverify.faults import error_as_success, set_field, shift_time, swap_fields

rules = [
    ToolResultMutation("stale-reading", "get_state", set_field("devices[*].temperature", 21)),
    ToolResultMutation("late-clock", "get_state", shift_time("observed_at", timedelta(hours=-6))),
    ToolResultMutation("owners-swapped", "get_presence", swap_fields("phones[0].owner", "phones[1].owner"), calls=[0]),
    ToolResultMutation("silent-failure", "lock_door", error_as_success({"locked": True})),
]
mutate_cassette("tests/cassettes/door.yaml", "faults/door.stale.yaml", rules)  # before_write= checks the output, as for a recording
```

## Two Kinds of Broken Run

- **Replay a mutated cassette**: the LLM responses are the recorded ones, so the final answer stays the same while the path under it is broken: a fault the answer does not show. `mutate_cassette` changes each tool call in the cassette and every recorded request's copy of its result, so the replay sees the changed result, `to_execution_result()` shows it, and request matching and drift stay quiet. `cassette("door.yaml", tool_mutations=rules)` replays the original cassette the same way without writing a file.
- **Run live with the same rules**: under `--agentverify-live`, or when recording, `cassette(..., tool_mutations=rules)` changes each result before the agent sees it, so the model reacts and the answer can change too. The recording keeps the changed result.

`rec.mutations` (and the return value of `mutate_cassette`) lists what changed, one `AppliedMutation` per tool call: the fault's `kind`, the tool, which of its calls (0-based), the places, and the requests whose copy was rewritten. `mutate_cassette` also writes it to `<dst stem>.manifest.json`, and names the kinds in the cassette's `metadata.mutations`. A rule that matched nothing is not listed: check the list before using the cassette. The same cassette and rules always give the same output.

## Rules and Changes

`ToolResultMutation(kind, tool, changes, calls=None)` applies `changes` (one or a list) to the results of `tool` (`"*"` for any), on the calls numbered in `calls` (0-based among that tool's calls; `None` for all). `kind` names the fault, for the manifest and for [judge calibration](#calibrating-a-judge) (`JudgePair(kind=...)`).

A change names a place by the end of its path, as [`iter_request_texts`](cassettes.md#checking-what-the-model-was-sent) prints it: `temp`, `properties.city`, `devices[*].owner` (`[*]` is any index). So the same rule finds the place in the tool's own result and in the provider's copy of it, whatever wrapping each adds. JSON text inside a result is read as the value it holds, and written back as JSON.

| Change | Does |
|---|---|
| `set_field(path, value)` | sets every matching place to `value` (a stale reading, a wrong owner) |
| `replace_field(path, fn)` | sets every matching place to `fn(old value)` |
| `replace_text(old, new)` | replaces text in every string of the result, a plain-text result included |
| `drop_field(path)` | removes every matching place (a missing field, a device that disappeared) |
| `swap_fields(a, b)` | swaps the first place matching `a` and the first matching `b` |
| `shift_time(path, delta)` | moves a time: ISO 8601 text keeps its format; a number is epoch seconds (milliseconds above 10^12) |
| `duplicate_item(path, index=-1)` | repeats one item of a matching list right after itself (the same event twice) |
| `error_as_success(result="ok")` | shows a tool error as a success returning `result` (in a live run, give it in the shape the tool returns) |

The rules and changes are in `agentverify.faults`. They are provisional until 1.1: names and shapes may still change up to that release. Only tool results change: changing a tool's arguments would make its replay miss. Calls that run for real on replay (`run_on_replay`) have no recorded result to change. CrewAI hands a tool's error to the agent as text, so `error_as_success` does not apply there; change the text with `replace_text` instead.

## Calibrating a Judge

`calibrate_judge(pairs, judge)` measures how well a judge tells broken runs from unbroken ones. agentverify does not judge: `judge` is your function, it may call any model, and it returns `True` when it flags a run.

```python
from agentverify import JudgePair, calibrate_judge

pairs = [
    JudgePair(original=run, mutated=broken, kind="stale-reading", shown="trajectory", answer_changed=False)
    for run, broken in my_pairs  # what your judge takes for each run: an ExecutionResult, a text, ...
]
report = calibrate_judge(pairs, my_judge, repeats=3, max_calls=2000, judge_cassettes="tests/judge_cassettes", judge_provider="anthropic")
print(report)            # a table by group
report.to_dict()         # the same, for a file
```

- **False flags**: the share of unbroken runs the judge flags. **Recall**: the share of broken runs it flags. **Discrimination**: the share of pairs where it flags only the broken run, less the share where it flags only the unbroken one. Each with the 95% Wilson interval (for discrimination, of its two shares).
- The same by `kind`, by `shown` (`"answer"` when the judge saw only the final answer, `"trajectory"` when it saw the path too), and by `answer_changed` (`false` for a replayed mutated cassette, `true` for a live run whose answer changed, `unknown`).
- With people's verdicts on the runs (`human_original`, `human_mutated`: `True` for flagged), Cohen's kappa between them and the judge.
- `repeats` asks about each run that many times, and every answer counts. `max_calls` raises before any call when the pairs need more.
- With `judge_cassettes`, each judge call is recorded in that directory (`pair-<i>-<original|mutated>-<repeat>.yaml`, with `judge_provider`) the first time and replayed after, so the calibration reruns in CI without a model. Keep the pairs in the same order.
