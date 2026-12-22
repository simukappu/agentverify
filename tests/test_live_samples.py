"""Tests for live-run samples, per-assertion results, and the results file (--agentverify-runs, --agentverify-samples, --agentverify-results)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

# Imported here so pytester's in-process runs, which drop modules first imported during a run, keep them.
import agentverify._checks  # noqa: F401
import agentverify.cassette.tool_hooks  # noqa: F401
import agentverify.live  # noqa: F401
import agentverify.plugin  # noqa: F401
from agentverify import ExecutionResult, ToolCall, assert_all, assert_final_output, assert_no_tool_call, assert_tool_calls
from agentverify import _checks
from agentverify.cassette.recorder import _resolve_provider
from agentverify.errors import SafetyRuleViolationError
from agentverify.live import sample_path, summarize
from agentverify.stats import pass_at_k, pass_hat_k, wilson

_resolve_provider("openai")  # imports every installed provider SDK now, not inside a run

pytest_plugins = ["pytester"]

AGENT = """
import pytest
from agentverify import ExecutionResult, ToolCall, assert_final_output, assert_tool_calls
from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
from agentverify.models import TokenUsage

RUNS = []

def fake_agent(rec):
    RUNS.append(1)
    rec.record(
        NormalizedRequest(messages=[{"role": "user", "content": "weather?"}], model="gpt-test"),
        NormalizedResponse(content="sunny" if len(RUNS) != 2 else "rainy", token_usage=TokenUsage(3, 4), raw_metadata={"model": "gpt-test-2026-12-01"}),
    )
    return ExecutionResult.from_flat_tool_calls([ToolCall("get_weather", {"city": "Tokyo"})], final_output=rec._interactions[-1][1].content)

def test_agent(cassette):
    with cassette("weather.yaml") as rec:
        result = fake_agent(rec)
    assert_tool_calls(result, [ToolCall("get_weather", {"city": "Tokyo"})], tag="outer")
    assert_final_output(result, contains="sunny", tag="content")
    assert_final_output(result, contains="y", tag="content")

def test_without_cassette():
    RUNS.append(0)
"""


def _run(pytester, source, *args):
    pytester.makepyfile(source)
    return pytester.runpytest_inprocess("-p", "agentverify", *args)


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_runs_unmarked_cassette_tests_and_saves_samples(pytester):
    pytester.mkdir("cassettes")
    original = pytester.path / "cassettes" / "weather.yaml"
    original.write_text("interactions: []\n")
    result = _run(pytester, AGENT, "--agentverify-live", "--agentverify-runs=3", "--agentverify-samples=samples")
    result.assert_outcomes(failed=1, passed=1)
    result.stdout.fnmatch_lines(["*passed 2 of 3 live runs (67%), below the required 100%*", "*run 2: assert_final_output#1: *"])
    assert original.read_text() == "interactions: []\n"
    folder = pytester.path / "samples" / "test_runs_unmarked_cassette_tests_and_saves_samples" / "test_agent"
    saved = sorted(p.name for p in folder.iterdir())
    assert saved == ["weather.sample-1.yaml", "weather.sample-2.yaml", "weather.sample-3.yaml"]
    document = yaml.safe_load((folder / "weather.sample-2.yaml").read_text())
    sample = document["metadata"]["sample"]
    assert sample["run"] == 2 and sample["test"].endswith("::test_agent")
    assert (sample["input_tokens"], sample["output_tokens"]) == (3, 4) and sample["duration_ms"] >= 0
    assert document["interactions"][0]["response"]["model"] == "gpt-test-2026-12-01"


def test_results_file_has_runs_assertions_and_summaries(pytester):
    result = _run(pytester, AGENT, "--agentverify-live", "--agentverify-runs=3", "--agentverify-results=out/results.jsonl")
    result.assert_outcomes(failed=1, passed=1)
    out = result.stdout.str()
    assert "  assert_tool_calls#1 [outer]      3/3\n" in out and "  assert_final_output#1 [content]  2/3\n" in out
    rows = _rows(pytester.path / "out" / "results.jsonl")
    runs = [r for r in rows if r["type"] == "run" and r["test"].endswith("::test_agent")]
    assert [r["outcome"] for r in runs] == ["passed", "failed", "passed"]
    assert runs[1]["error"].startswith("assert_final_output#1: ")
    assert runs[0]["models"] == ["gpt-test"] and runs[0]["response_models"] == ["gpt-test-2026-12-01"]
    assert (runs[0]["input_tokens"], runs[0]["output_tokens"], runs[0]["samples"]) == (3, 4, [])
    asserts = [r for r in rows if r["type"] == "assert" and r["run"] == 2]
    assert [(r["assertion"], r["tag"], r["passed"]) for r in asserts] == [
        ("assert_tool_calls#1", "outer", True),
        ("assert_final_output#1", "content", False),
        ("assert_final_output#2", "content", True),
    ]
    summaries = {(r["test"].split("::")[-1], r["assertion"]): r for r in rows if r["type"] == "summary"}
    test = summaries[("test_agent", None)]
    assert (test["passed"], test["runs"], test["pass_at_k"]["3"], test["pass_hat_k"]["3"]) == (2, 3, 1.0, 0.0)
    assert summaries[("test_agent", "assert_final_output#1")]["tag"] == "content"
    assert not any(r["test"].endswith("::test_without_cassette") for r in rows)  # not a live run: it uses no cassette


def test_marker_runs_win_and_a_bare_marker_gives_the_rate(pytester):
    source = """
import pytest

@pytest.mark.agentverify(runs=2)
def test_marked(cassette):
    pass

@pytest.mark.agentverify(min_pass_rate=0.5)
def test_rate(cassette):
    assert False
"""
    result = _run(pytester, source, "--agentverify-live", "--agentverify-runs=4")
    result.stdout.fnmatch_lines(["*test_marked: 2/2 passed (100%), required 100%", "*test_rate: 0/4 passed (0%), required 50%"])


def test_plain_asserts_still_stop_the_run(pytester):
    source = """
from agentverify import ExecutionResult, assert_final_output

def test_agent(cassette):
    result = ExecutionResult(final_output="x")
    assert False, "stops here"
    assert_final_output(result, contains="never")
"""
    result = _run(pytester, source, "--agentverify-live", "--agentverify-runs=1", "--agentverify-results=r.jsonl")
    result.assert_outcomes(failed=1)
    rows = _rows(pytester.path / "r.jsonl")
    assert [r["type"] for r in rows] == ["run", "summary", "cost"] and "stops here" in rows[0]["error"]


def test_skipped_runs_are_rows_and_are_not_summarized(pytester):
    source = """
import pytest

def test_skips(cassette):
    pytest.skip("no key")
"""
    result = _run(pytester, source, "--agentverify-live", "--agentverify-runs=2", "--agentverify-results=r.jsonl")
    result.assert_outcomes(skipped=1)
    rows = _rows(pytester.path / "r.jsonl")
    assert [(r["type"], r["outcome"]) for r in rows] == [("run", "skipped"), ("run", "skipped")]


@pytest.mark.parametrize("option", ["--agentverify-runs=2", "--agentverify-samples=s", "--agentverify-results=r.jsonl"])
def test_options_need_live(pytester, option):
    result = _run(pytester, "def test_x(): pass\n", option)
    result.stderr.fnmatch_lines([f"*{option.split('=')[0]} need --agentverify-live*"])


def test_runs_must_be_positive(pytester):
    result = _run(pytester, "def test_x(): pass\n", "--agentverify-live", "--agentverify-runs=0")
    result.stderr.fnmatch_lines(["*--agentverify-runs must be a positive integer, got 0*"])


def test_results_are_not_written_by_xdist_workers(tmp_path):
    class Config:
        workerinput = {}

        def getoption(self, name, default=None):
            return str(tmp_path / "r.jsonl")

    agentverify.live.write_results(Config())
    assert not (tmp_path / "r.jsonl").exists()


def test_sample_path_is_per_test(tmp_path):
    cassette = tmp_path / "tests" / "cassettes" / "a.json"
    test_file = tmp_path / "tests" / "test_door.py"
    assert sample_path("out", cassette, test_file, "test_x[a/b c]", tmp_path, 4) == Path("out/tests/test_door/test_x[a_b_c]/a.sample-4.json")
    assert sample_path("out", Path("/elsewhere/b.yaml"), Path("/elsewhere/test_y.py"), "test_y", tmp_path, 1) == Path("out/test_y/test_y/b.sample-1.yaml")


def test_statistics():
    assert wilson(0, 0) == (0.0, 1.0)
    low, high = wilson(8, 10)
    assert round(low, 3) == 0.490 and round(high, 3) == 0.943
    assert wilson(10, 10)[1] == 1.0 and wilson(0, 10)[0] == 0.0
    assert pass_at_k(2, 5, 1) == pytest.approx(0.4) and pass_at_k(2, 5, 4) == 1.0
    assert pass_hat_k(4, 5, 2) == pytest.approx(0.6) and pass_hat_k(1, 5, 2) == 0.0


def test_summarize_takes_the_first_tag():
    rows = [
        {"type": "assert", "test": "t", "run": 1, "assertion": "a#1", "tag": None, "passed": True},
        {"type": "assert", "test": "t", "run": 2, "assertion": "a#1", "tag": "outer", "passed": False},
    ]
    [summary] = summarize(rows)
    assert (summary["tag"], summary["passed"], summary["runs"], summary["rate"]) == ("outer", 1, 2, 0.5)


RESULT = ExecutionResult.from_flat_tool_calls([ToolCall("delete_all", {})], final_output="done")


def test_outside_a_live_run_assertions_raise():
    with pytest.raises(SafetyRuleViolationError):
        assert_no_tool_call(RESULT, ["delete_all"], tag="outer")


def test_a_collecting_run_records_the_outermost_assertion_once():
    collector = _checks.start()
    try:
        assert_no_tool_call(RESULT, ["delete_all"], tag="outer")
        assert_all(RESULT, lambda r: assert_tool_calls(r, [ToolCall("delete_all", {})]), lambda r: assert_final_output(r, equals="no"))
        with pytest.raises(ValueError):
            assert_final_output(RESULT)  # a misuse is not an assertion result
    finally:
        _checks.stop()
    assert [(c.assertion, c.tag, c.passed) for c in collector.checks] == [
        ("assert_no_tool_call#1", "outer", False),
        ("assert_tool_calls#1", None, True),
        ("assert_final_output#1", None, False),
    ]
    assert [c.assertion for c in collector.failed] == ["assert_no_tool_call#1", "assert_final_output#1"]


def test_a_cassette_opened_outside_a_run_is_not_a_sample(pytester):
    source = """
import agentverify.live

def test_agent(cassette):
    agentverify.live._current = None  # as if another plugin ran the test
    with cassette("weather.yaml") as rec:
        pass
    assert rec.sample is None and "agentverify-live" in str(rec.cassette_path)
"""
    result = _run(pytester, source, "--agentverify-live", "--agentverify-runs=1", "--agentverify-samples=s")
    result.assert_outcomes(passed=1)
    assert not (pytester.path / "s").exists()


def test_run_row_counts_each_model_once():
    from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
    from agentverify.live import _Run, _run_row
    from agentverify.models import TokenUsage

    class Recorder:
        sample = None
        _duration_ms = None
        _interactions = [
            (NormalizedRequest(messages=[], model="m"), NormalizedResponse(token_usage=TokenUsage(1, 2), raw_metadata={"model": "m-1"})),
            (NormalizedRequest(messages=[], model="m"), NormalizedResponse(raw_metadata={"model": "m-1"})),
            (NormalizedRequest(messages=[], model=""), NormalizedResponse()),
        ]

    row = _run_row("t", 1, "passed", None, _Run(1, [Recorder()]))
    # Two calls reported no usage, so the counts are unknown, not the one that did; the budget still counts what was reported.
    assert (row["models"], row["response_models"], row["input_tokens"], row["output_tokens"], row["duration_ms"]) == (["m"], ["m-1"], None, None, 0.0)
    assert row["by_model"]["m-1"]["input_tokens"] is None and row["cost_usd"] is None
    from agentverify.live import _known_tokens

    assert _known_tokens(_Run(1, [Recorder()])) == 3


def test_bedrock_responses_take_the_version_from_the_model_id(tmp_path):
    from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
    from agentverify.cassette.io import load_cassette
    from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder

    path = tmp_path / "b.yaml"
    with LLMCassetteRecorder(path, mode=CassetteMode.RECORD, provider="bedrock") as rec:
        rec.record(NormalizedRequest(messages=[], model="anthropic.claude-3-5-haiku-20241022-v1:0"), NormalizedResponse(content="a"))
        rec.record(NormalizedRequest(messages=[], model=""), NormalizedResponse(content="b"))
    _, interactions = load_cassette(path)
    assert [r.raw_metadata for _, r in interactions] == [{"model": "anthropic.claude-3-5-haiku-20241022-v1:0"}, {}]


def test_collect_false_keeps_assertions_raising(pytester):
    source = """
import pytest
from agentverify import ExecutionResult, assert_final_output
from agentverify.errors import FinalOutputError

@pytest.mark.agentverify(collect=False)
def test_checks_the_assertion(cassette):
    with pytest.raises(FinalOutputError):
        assert_final_output(ExecutionResult(final_output="x"), contains="y")
"""
    result = _run(pytester, source, "--agentverify-live", "--agentverify-runs=2")
    result.assert_outcomes(passed=1)
    bad = """
import pytest

@pytest.mark.agentverify(collect="no")
def test_bad(cassette):
    pass
"""
    result = _run(pytester, bad, "--agentverify-live", "--agentverify-runs=1")
    result.stderr.fnmatch_lines(["*agentverify(collect=...) must be True or False*"])


BUDGET = """
from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
from agentverify.models import TokenUsage

def call(rec):
    rec.record(NormalizedRequest(messages=[], model="m"), NormalizedResponse(content="a", token_usage=TokenUsage(30, 20)))

def test_first(cassette):
    with cassette("a.yaml") as rec:
        call(rec)
        call(rec)

def test_second(cassette):
    with cassette("b.yaml") as rec:
        call(rec)
"""


@pytest.mark.parametrize("option, used", [("--agentverify-max-calls=3", "4 used"), ("--agentverify-max-tokens=150", "200 used")])
def test_the_budget_skips_the_runs_after_it_is_spent(pytester, option, used):
    result = _run(pytester, BUDGET, "--agentverify-live", "--agentverify-runs=3", option, "--agentverify-results=r.jsonl")
    result.assert_outcomes(passed=1, skipped=1)
    result.stdout.fnmatch_lines([f"*test_first: 2/2 passed (100%), required 100%", f"*run 3 skipped: the live-run budget of * is spent ({used})*", f"*test_second: 0/0 passed (no runs counted)*", f"*runs 1-3 skipped: the live-run budget*"])
    rows = _rows(pytester.path / "r.jsonl")
    runs = [(r["test"].split("::")[1], r["run"], r["outcome"]) for r in rows if r["type"] == "run"]
    assert runs == [("test_first", 1, "passed"), ("test_first", 2, "passed"), ("test_first", 3, "skipped"), ("test_second", 1, "skipped"), ("test_second", 2, "skipped"), ("test_second", 3, "skipped")]
    assert next(r for r in rows if r["type"] == "summary" and r["test"].endswith("test_first"))["runs"] == 2


@pytest.mark.parametrize("option", ["--agentverify-max-calls=0", "--agentverify-max-tokens=-1"])
def test_the_budget_must_be_positive(pytester, option):
    result = _run(pytester, "def test_x(): pass\n", "--agentverify-live", option)
    result.stderr.fnmatch_lines([f"*{option.split('=')[0]} must be a positive integer*"])


# --- assert_that and raising() -------------------------------------------------

def test_assert_that_outside_a_live_run():
    from agentverify import ConditionError, assert_that

    assert_that(True)
    assert_that(lambda: [1])
    with pytest.raises(ConditionError, match=r"the condition \(A-1\) is false: no notice queued"):
        assert_that(False, message="no notice queued", name="A-1")
    with pytest.raises(ConditionError, match="raised KeyError") as error:
        assert_that(lambda: {}["missing"])
    assert isinstance(error.value.__cause__, KeyError)


def test_assert_that_is_counted_by_name_and_raising_turns_collection_off():
    from agentverify import ToolPolicyError, assert_that, assert_tool_calls_allowed, raising

    collector = _checks.start()
    try:
        assert_that(True, name="A-presence-4", tag="outer")
        assert_that(False, name="A-presence-4", tag="outer")  # a repeat of a name gets its number
        assert_that(lambda: 1 / 0, tag="content")
        with raising():
            with pytest.raises(ToolPolicyError):  # a helper that acts on the failure sees it
                assert_tool_calls_allowed(RESULT, allowed={"get_weather": {}})
            assert_that(True)  # not recorded either
        assert_tool_calls_allowed(RESULT, allowed={"get_weather": {}})  # recorded again after the block
    finally:
        _checks.stop()
    assert [(c.assertion, c.tag, c.passed) for c in collector.checks] == [
        ("A-presence-4", "outer", True),
        ("A-presence-4#2", "outer", False),
        ("assert_that#1", "content", False),
        ("assert_tool_calls_allowed#1", None, False),
    ]


def test_raising_holds_per_async_task():
    import asyncio

    from agentverify import assert_that, raising

    collector = _checks.start()

    async def helper():
        with raising():
            await asyncio.sleep(0)
            with pytest.raises(AssertionError):
                assert_that(False, name="inside")

    async def other():
        await asyncio.sleep(0)
        assert_that(False, name="outside")

    async def main():
        await asyncio.gather(helper(), other())

    try:
        asyncio.run(main())
    finally:
        _checks.stop()
    assert [c.assertion for c in collector.checks] == ["outside"]


def test_assert_that_in_the_results_file(pytester):
    source = """
from agentverify import assert_that

def test_counts(cassette):
    assert_that(False, name="A-notice-1", tag="outer", message="no notice")
    assert_that(True, name="A-notice-2", tag="content")
"""
    result = _run(pytester, source, "--agentverify-live", "--agentverify-runs=2", "--agentverify-results=r.jsonl")
    result.assert_outcomes(failed=1)
    rows = [r for r in _rows(pytester.path / "r.jsonl") if r["type"] == "assert"]
    assert [(r["assertion"], r["tag"], r["passed"]) for r in rows] == [("A-notice-1", "outer", False), ("A-notice-2", "content", True)] * 2
    assert "no notice" in rows[0]["error"]


def test_assert_that_review_fixes():
    import asyncio

    from agentverify import ConditionError, assert_that, raising

    async def queued():
        return False

    with pytest.raises(TypeError, match="await an async condition"):
        assert_that(queued)

    class Ambiguous:
        def __bool__(self):
            raise ValueError("the truth value is ambiguous")

    with pytest.raises(ConditionError, match="ambiguous"):
        assert_that(lambda: Ambiguous())
    with pytest.raises(ConditionError, match="raised TypeError: bad"):
        assert_that(lambda: (_ for _ in ()).throw(TypeError("bad")))
    with pytest.raises(ConditionError, match="'notice_id'"):
        assert_that(lambda: {}["notice_id"])
    for bad in (4, "", "A#2", "assert_tool_calls"):
        with pytest.raises(ValueError):
            assert_that(True, name=bad)
    # Left in another context than it was entered in (an async fixture's teardown), raising() does not fail.
    import contextvars

    block = raising()
    block.__enter__()
    try:
        contextvars.copy_context().run(lambda: block.__exit__(None, None, None))
    finally:
        _checks._raising.set(False)

    class Awaitable:
        def __await__(self):
            yield

    with pytest.raises(TypeError, match="await an async condition"):
        assert_that(lambda: Awaitable())
    collector = _checks.start()
    try:
        assert_that(False, name="after")
    finally:
        _checks.stop()
    assert [c.assertion for c in collector.checks] == ["after"]
    asyncio.run(asyncio.sleep(0))
