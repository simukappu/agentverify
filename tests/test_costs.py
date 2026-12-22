"""Cost per task: run rows, cost rows, the marker's limits, the session summary, and agentverify compare."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# Imported here so pytester's in-process runs keep them (as in test_live_samples).
import agentverify._checks  # noqa: F401
import agentverify.cassette.tool_hooks  # noqa: F401
import agentverify.live  # noqa: F401
import agentverify.plugin  # noqa: F401
import agentverify.pricing  # noqa: F401
from agentverify.cassette.recorder import _resolve_provider

_resolve_provider("openai")  # imports every installed provider SDK now, not inside a run
from agentverify import costs
from agentverify.cli import main
from agentverify.costs import Change, compare, cost_rows, over_limits, percentile, summary_line, usd_places

pytest_plugins = ["pytester"]

AGENT = """
import pytest
from agentverify import ExecutionResult, assert_that
from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
from agentverify.cassette.tools import call_tool
from agentverify.models import TokenUsage

RUNS = []

def agent(rec, model, ok=True):
    RUNS.append(1)
    response = NormalizedResponse(content="done", token_usage=TokenUsage(1_000_000, 100_000, 500_000, 0), raw_metadata={"model": model}, elapsed_ms=1500.0)
    rec.record(NormalizedRequest(messages=[{"role": "user", "content": "renew"}], model=model), response)
    call_tool("lookup", {"id": 1}, lambda: {"ok": True})
    assert_that(ok, name="renewed")

@pytest.mark.agentverify(group="renewal")
def test_cheap(cassette):
    with cassette("c.yaml") as rec:
        agent(rec, "cheap-model", ok=len(RUNS) % 2 == 0)

@pytest.mark.agentverify(group="renewal", max_cost_per_pass=5, max_cost_p90=10, max_duration_p90_ms=1_000_000)
def test_dear(cassette):
    with cassette("d.yaml") as rec:
        agent(rec, "dear-model")

@pytest.mark.agentverify(max_cost_per_pass=0.0001)
def test_over(cassette):
    with cassette("e.yaml") as rec:
        agent(rec, "dear-model")

@pytest.mark.agentverify(max_cost_p90=1)
def test_unpriced(cassette):
    with cassette("f.yaml") as rec:
        agent(rec, "no-such-model")
"""

PRICES = """
[models."cheap-model"]
input = 0.10
output = 0.40
cache_read = 0.01

[models."dear-model"]
input = 3.0
output = 15.0
"""


def _session(pytester, *args):
    pytester.makepyfile(AGENT)
    pytester.makefile(".toml", prices=PRICES)
    return pytester.runpytest_inprocess("-p", "agentverify", "--agentverify-live", "--agentverify-runs=4", "--agentverify-prices=prices.toml", *args)


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_live_runs_write_cost_per_task(pytester):
    result = _session(pytester, "--agentverify-results=r.jsonl")
    result.assert_outcomes(passed=1, failed=3)  # cheap fails half its runs; over and unpriced fail their limits
    rows = _rows(pytester.path / "r.jsonl")
    run = next(r for r in rows if r["type"] == "run" and r["test"].endswith("test_dear"))
    assert run["group"] == "renewal" and run["llm_calls"] == 1 and run["tool_calls"] == 1 and run["llm_ms"] == 1500.0
    assert run["cost_usd"] == pytest.approx(1_000_000 * 3e-6 + 100_000 * 15e-6)  # no cache price: the cache is charged as input
    assert run["by_model"]["dear-model"]["cache_read_tokens"] == 500_000 and run["cache_read_tokens"] == 500_000
    cheap = next(r for r in rows if r["type"] == "cost" and r["test"] and r["test"].endswith("test_cheap"))
    per_run = 500_000 * 0.1e-6 + 500_000 * 0.01e-6 + 100_000 * 0.4e-6
    assert cheap["cost_usd"]["mean"] == pytest.approx(per_run) and cheap["passed"] == 2 and cheap["cost_per_pass"] == pytest.approx(per_run * 2)
    assert cheap["prices"].endswith("prices.toml") and cheap["unpriced"] == []
    group = next(r for r in rows if r["type"] == "cost" and r["group"] == "renewal")
    assert group["runs"] == 8 and set(group["by_model"]) == {"cheap-model", "dear-model"}
    unpriced = next(r for r in rows if r["type"] == "cost" and r["test"] and r["test"].endswith("test_unpriced"))
    assert unpriced["cost_usd"] is None and unpriced["unpriced"] == ["no-such-model"]
    text = result.stdout.str()
    assert "max_cost_per_pass=0.0001: cost per passed run $" in text and "is over it" in text
    assert "max_cost_p90=1.0: cannot be checked (no price for no-such-model)" in text
    assert "cost per run p50 $" in text and "group renewal: 6/8 passed" in text and "time p50" in text


def test_compare_two_sessions(pytester, capsys):
    import shutil

    _session(pytester, "--agentverify-results=before.jsonl")
    shutil.copy(pytester.path / "before.jsonl", pytester.path / "after.jsonl")
    before, after = (str(pytester.path / name) for name in ("before.jsonl", "after.jsonl"))
    assert main(["compare", before, after, "--by", "group"]) == 0
    out = capsys.readouterr().out
    assert "renewal  (8 runs -> 8 runs)" in out and "cost per pass (USD)" in out and "no clear change" in out and "cost per run by model (USD)" in out
    assert main(["compare", before, after, "--json"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert all(line["prices"][0] == line["prices"][1] for line in lines)
    assert main(["compare", before, str(pytester.path / "nothing.jsonl")]) == 2


def test_compare_names_a_real_change_and_different_prices(tmp_path, capsys):
    def runs(cost, passed, prices):
        rows = [{"type": "run", "test": "t", "group": None, "run": i, "outcome": "passed" if i < passed else "failed", "cost_usd": cost + i * 0.0001,
                 "duration_ms": 1000.0, "llm_ms": 800.0, "tool_ms": 100.0, "input_tokens": 10, "output_tokens": 5, "by_model": {"m": {"cost_usd": cost}}} for i in range(10)]
        return rows + [{"type": "cost", "prices": prices}]

    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in runs(0.02, 10, "litellm 1.0")))
    (tmp_path / "b.jsonl").write_text("\n".join(json.dumps(r) for r in runs(0.01, 10, "litellm 2.0")))
    assert main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]) == 0
    out = capsys.readouterr().out
    assert any("cost per run (USD)" in line and line.rstrip().endswith("lower") for line in out.splitlines())
    assert "the files used different prices" in out
    (tmp_path / "c.jsonl").write_text(json.dumps({"type": "run", "test": "other", "outcome": "passed"}))
    assert main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "c.jsonl")]) == 0
    assert "no test has counted runs in both files" in capsys.readouterr().out
    with pytest.raises(ValueError):
        compare([], [], by="model")


def test_the_pieces():
    assert percentile([], 50) is None and percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 90) == 5
    assert Change("cost", 1.0, 0.5, -0.6, -0.4).verdict == "lower" and Change("cost", 1.0, 1.5, 0.1, 0.9).verdict == "higher"
    assert Change("cost", 1.0, None).change is None and Change("cost", 1.0, None).verdict == "not in both"
    assert Change("cost", 1.0, 1.0).verdict == "no clear change"
    row = {"test": "t", "passed": 0, "cost_usd": {"p90": 0.2, "p50": 0.1}, "cost_per_pass": None, "duration_ms": None, "unpriced": []}
    assert over_limits(row, {"max_cost_per_pass": 1}) == ["max_cost_per_pass=1: cannot be checked (no passed run)"]
    assert over_limits(row, {"max_duration_p90_ms": 5}) == ["max_duration_p90_ms=5: cannot be checked (no time recorded)"]
    assert summary_line({**row, "duration_ms": {"p50": 2000.0}}) == "cost per run p50 $0.1000 p90 $0.2000 · per pass - (no passed run) · time p50 2.0s"
    assert summary_line({"cost_usd": None, "unpriced": ["x"], "duration_ms": None}) == "cost - (no price for x)"
    # Small amounts keep two significant digits; a zero keeps four places.
    assert summary_line({"cost_usd": {"p50": 0.00029, "p90": 0.0}, "cost_per_pass": 0.000000004, "duration_ms": None}) == "cost per run p50 $0.00029 p90 $0.0000 · per pass $0.00000000"
    assert usd_places(0.0018, 0.00072) == 5 and usd_places(None, 0.0) == 4
    from agentverify.cli import _number

    assert _number("tokens per run", -0.3, signed=True) == "+0" and _number("tokens per run", -2.6, signed=True) == "-3"
    assert summary_line({"cost_usd": None, "unpriced": [], "duration_ms": None}) == ""
    # Partly priced runs are not totalled; a skipped run is not counted.
    rows = [{"type": "run", "test": "t", "outcome": "passed", "cost_usd": 0.1, "by_model": {"a": {"calls": 1, "cost_usd": None}}},
            {"type": "run", "test": "t", "outcome": "passed", "cost_usd": None, "by_model": {"a": {"calls": 1, "cost_usd": 0.1}}},
            {"type": "run", "test": "t", "outcome": "skipped"}]
    [row] = cost_rows(rows)
    assert row["runs"] == 2 and row["cost_usd"] is None and row["cost_per_pass"] is None and row["by_model"]["a"]["calls"] == 2 and row["by_model"]["a"]["cost_usd"] is None


def test_marker_settings_are_checked(pytester):
    pytester.makepyfile("""
import pytest

@pytest.mark.agentverify(group="")
def test_a(cassette): pass

@pytest.mark.agentverify(max_cost_p90=-1)
def test_b(cassette): pass
""")
    result = pytester.runpytest_inprocess("-p", "agentverify", "--agentverify-live", "--agentverify-runs=1")
    assert result.ret != 0 and "agentverify(group=...) must be non-empty text" in result.stdout.str() + result.stderr.str()
    pytester.makepyfile("""
import pytest

@pytest.mark.agentverify(max_cost_p90=-1)
def test_b(cassette): pass
""")
    result = pytester.runpytest_inprocess("-p", "agentverify", "--agentverify-live", "--agentverify-runs=1")
    assert result.ret != 0 and "agentverify(max_cost_p90=...) must be a positive number" in result.stdout.str() + result.stderr.str()
    # An explicit None is the default the marker's help shows: no group, no limit.
    pytester.makepyfile("""
import pytest

@pytest.mark.agentverify(group=None, max_cost_p90=None, max_cost_per_pass=None, max_duration_p90_ms=None)
def test_d(cassette): pass
""")
    assert pytester.runpytest_inprocess("-p", "agentverify").ret == 0
    # Outside a live session too, and on a test that sets no runs.
    pytester.makepyfile("""
import pytest

@pytest.mark.agentverify(max_cost_p90="cheap")
def test_c(cassette): pass
""")
    result = pytester.runpytest_inprocess("-p", "agentverify")
    assert result.ret != 0 and "agentverify(max_cost_p90=...) must be a positive number" in result.stdout.str() + result.stderr.str()
    for value in ('float("nan")', 'float("inf")'):
        pytester.makepyfile(f"""
import pytest

@pytest.mark.agentverify(max_cost_per_pass={value})
def test_e(cassette): pass
""")
        result = pytester.runpytest_inprocess("-p", "agentverify")
        assert result.ret != 0 and "agentverify(max_cost_per_pass=...) must be a positive number" in result.stdout.str() + result.stderr.str()


def test_compare_intervals_are_reproducible():
    rows = [{"type": "run", "test": "t", "outcome": "passed" if i % 3 else "failed", "cost_usd": 0.01 * (i % 4 + 1), "duration_ms": 100.0 * i} for i in range(12)]
    first = [c.to_dict() for c in compare(rows, rows[::-1])]
    second = [c.to_dict() for c in compare(rows, rows[::-1])]
    assert first == second and costs._RESAMPLES == 2000


def test_call_times_are_recorded_and_replayed(tmp_path):
    from agentverify import step_probe
    from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse, _record
    from agentverify.cassette.io import _deserialize_response, _serialize_response
    from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder

    data = _serialize_response(NormalizedResponse(content="x", elapsed_ms=812.5))
    assert data["elapsed_ms"] == 812.5 and _deserialize_response(data).elapsed_ms == 812.5
    assert _deserialize_response({"elapsed_ms": True}).elapsed_ms is None and "elapsed_ms" not in _serialize_response(NormalizedResponse())

    class Adapter:
        def normalize_response(self, response):
            return NormalizedResponse(content=response)

    rec = LLMCassetteRecorder(tmp_path / "c.yaml", mode=CassetteMode.RECORD)
    _record(rec, Adapter(), NormalizedRequest(messages=[], model="m"), "no time", False)
    import time

    _record(rec, Adapter(), NormalizedRequest(messages=[], model="m"), "timed", False, time.monotonic() - 0.01)
    assert rec._interactions[0][1].elapsed_ms is None and rec._interactions[1][1].elapsed_ms >= 10
    # Calls merged into one step (step_probe) add up their times.
    with rec:
        with step_probe("both"):
            rec.record(NormalizedRequest(messages=[], model="m"), NormalizedResponse(content="a", elapsed_ms=100.0))
            rec.record(NormalizedRequest(messages=[], model="m"), NormalizedResponse(content="b", elapsed_ms=50.0))
            rec.record(NormalizedRequest(messages=[], model="m"), NormalizedResponse(content="c"))
    merged = [s for s in rec.to_execution_result().steps if s.name == "both"]
    assert merged and merged[0].duration_ms == 150.0


def test_compare_output_without_costs(tmp_path, capsys):
    rows = [{"type": "run", "test": "t", "outcome": "passed", "duration_ms": 10.0 * i} for i in range(1, 6)]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    assert main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "a.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "by model" not in out and "time per run (ms)" in out and "pass rate" in out and "+0%" in out


def test_compare_when_only_one_side_has_costs(tmp_path, capsys):
    plain = [{"type": "run", "test": "t", "outcome": "passed", "duration_ms": 10.0} for _ in range(3)]
    priced = [{**row, "cost_usd": 0.01} for row in plain]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in plain))
    (tmp_path / "b.jsonl").write_text("\n".join(json.dumps(r) for r in priced))
    assert main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]) == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if "cost per run (USD)" in l)
    assert "-" in line and line.rstrip().endswith("not in both")


# --- review fixes ----------------------------------------------------------------

class _FakeRecorder:
    def __init__(self, interactions):
        self._interactions = interactions
        self._tool_session = None
        self._duration_ms = 0.0
        self.sample = None


def test_run_rows_cost_nothing_without_calls_and_unknown_without_usage():
    from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
    from agentverify.live import _Run, _run_row
    from agentverify.models import TokenUsage
    from agentverify.pricing import Price, Prices, use_prices

    use_prices(Prices({"m": Price(1.0, 1.0)}, "test"))
    try:
        empty = _run_row("t", 1, "passed", None, _Run(1, [_FakeRecorder([])]))
        assert empty["cost_usd"] == 0.0 and empty["llm_calls"] == 0
        quiet = (NormalizedRequest(messages=[], model="m"), NormalizedResponse(content="x"))
        silent = _run_row("t", 1, "passed", None, _Run(1, [_FakeRecorder([quiet, quiet])]))  # named once
        assert silent["cost_usd"] is None and silent["unpriced"] == ["m (no usage reported)"]
        # A snapshot the table does not have is priced by the model asked for.
        snapshot = NormalizedResponse(content="x", token_usage=TokenUsage(1_000_000, 0), raw_metadata={"model": "m-2027-01-01"})
        row = _run_row("t", 1, "passed", None, _Run(1, [_FakeRecorder([(NormalizedRequest(messages=[], model="m"), snapshot)])]))
        assert row["cost_usd"] == pytest.approx(1.0)
    finally:
        use_prices(None)


def test_replays_are_priced_only_with_prices_set_on_purpose(tmp_path):
    from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
    from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder
    from agentverify.models import TokenUsage
    from agentverify.pricing import Price, Prices, prices_were_set, use_prices

    path = tmp_path / "c.yaml"
    with LLMCassetteRecorder(path, mode=CassetteMode.RECORD) as rec:
        rec.record(NormalizedRequest(messages=[], model="m"), NormalizedResponse(content="x", token_usage=TokenUsage(1_000_000, 0)))
    try:
        use_prices(Prices({"m": Price(2.0, 0.0)}, "found"), chosen=False)  # as when only LiteLLM's table is found
        assert not prices_were_set()
        assert rec.to_execution_result().total_cost_usd == pytest.approx(2.0)  # a recording run is priced
        replay = LLMCassetteRecorder(path, mode=CassetteMode.REPLAY)
        for request, _ in list(replay._interactions):
            replay.lookup(request)
        assert replay.to_execution_result().total_cost_usd is None
        use_prices(Prices({"m": Price(2.0, 0.0)}, "file"))
        assert prices_were_set() and replay.to_execution_result().total_cost_usd == pytest.approx(2.0)
    finally:
        use_prices(None)


def test_sanitizing_keeps_call_times_and_streams_end_at_their_last_chunk():
    import time

    from agentverify.cassette.adapters.base import NormalizedResponse, _TimedAccumulator
    from agentverify.cassette.sanitize import sanitize_interactions
    from agentverify.cassette.adapters.base import NormalizedRequest

    [(_, response)] = sanitize_interactions([(NormalizedRequest(messages=[], model="m"), NormalizedResponse(content="sk-" + "a" * 30, elapsed_ms=42.0))])
    assert response.elapsed_ms == 42.0

    class Inner:
        def __init__(self):
            self.items = []

        def add(self, item):
            self.items.append(item)

        def result(self):
            return NormalizedResponse(content="".join(self.items))

    timed = _TimedAccumulator(Inner())
    assert timed.last is None
    before = time.monotonic()
    timed.add("a")
    assert timed.last >= before and timed.result().content == "a"


def test_gemini_counts_thinking_and_tool_use_prompt_tokens():
    from types import SimpleNamespace

    from agentverify.cassette.adapters.gemini import GeminiAdapter

    usage = SimpleNamespace(prompt_token_count=100, tool_use_prompt_token_count=20, candidates_token_count=200, thoughts_token_count=1500, cached_content_token_count=40)
    response = SimpleNamespace(candidates=[], usage_metadata=usage, model_version="gemini-x")
    tokens = GeminiAdapter().normalize_response(response).token_usage
    assert (tokens.input_tokens, tokens.output_tokens, tokens.cache_read_tokens) == (120, 1700, 40)


def test_compare_says_when_the_runs_compared_differ(tmp_path, capsys):
    """A hard test skipped for the budget makes the group's pass rate look better with nothing better: compare says so."""
    def runs(test, outcome, n, skipped=0):
        return [{"type": "run", "test": test, "group": "g", "outcome": outcome, "duration_ms": 10.0} for _ in range(n)] + \
               [{"type": "run", "test": test, "group": "g", "outcome": "skipped"} for _ in range(skipped)]

    before = runs("easy", "passed", 10) + runs("hard", "failed", 10)
    after = runs("easy", "passed", 10) + runs("hard", "failed", 0, skipped=10)
    [comparison] = compare(before, after, by="group")
    assert comparison.differences == ["hard: only before (10 runs)", "skipped runs, left out: 0 -> 10"]
    assert comparison.to_dict()["differences"] == comparison.differences
    [by_test] = [c for c in compare(before + runs("easy", "passed", 2), after, by="test") if c.key == "easy"]
    assert by_test.differences == ["12 runs -> 10 runs"]
    assert compare(runs("easy", "passed", 3), runs("easy", "failed", 3), by="group")[0].differences == []
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in before))
    (tmp_path / "b.jsonl").write_text("\n".join(json.dumps(r) for r in after))
    assert main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--by", "group"]) == 0
    out = capsys.readouterr().out
    assert "note: the runs compared differ, so the rates may not be comparable:" in out and "    hard: only before (10 runs)" in out


def test_compare_lists_what_is_in_one_file_only(tmp_path, capsys):
    def run(test, outcome="passed", group="g"):
        return {"type": "run", "test": test, "group": group, "outcome": outcome, "duration_ms": 1.0, "cost_usd": 0.01, "by_model": {"m": {"cost_usd": 0.01}}}

    before = [run("a"), run("b"), run("c")]
    after = [run("a"), run("c", "skipped"), run("d")]
    found = {c.key: c for c in compare(before, after)}
    assert found["a"].changes and found["b"].differences == ["only in the first file"] and found["b"].runs == (1, 0)
    assert found["c"].differences == ["every run skipped in the second file"] and found["d"].differences == ["only in the second file"]
    assert found["b"].to_dict()["changes"] == []
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in before))
    (tmp_path / "b.jsonl").write_text("\n".join(json.dumps(r) for r in after))
    assert main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "not compared (test):" in out and "  b: only in the first file (1 runs)" in out and "  d: only in the second file (1 runs)" in out


def test_a_models_cost_is_unknown_when_part_of_it_is():
    """In compare, a model whose cost is unknown in a run has no mean: not the known part over all the runs."""
    def run(cost):
        return {"type": "run", "test": "t", "outcome": "passed", "duration_ms": 1.0, "cost_usd": cost, "by_model": {"m": {"cost_usd": cost}}}

    [comparison] = compare([run(0.02), run(None)], [run(0.01), run(0.01)])
    assert comparison.by_model["m"] == (None, pytest.approx(0.01))



def test_a_runs_tokens_are_unknown_when_a_call_reported_none():
    def run(tokens):
        return {"type": "run", "test": "t", "outcome": "passed", "duration_ms": 1.0, "input_tokens": tokens, "output_tokens": None if tokens is None else 0}

    [comparison] = compare([run(10), run(None)], [run(10), run(10)])
    tokens = next(c for c in comparison.changes if c.measure == "tokens per run")
    assert tokens.before is None and tokens.after == 10 and tokens.verdict == "not in both"
    row = next(r for r in cost_rows([run(10), run(None)]) if r["test"] == "t")
    assert row["tokens"] is None



def test_compare_lists_a_test_whose_runs_were_all_skipped():
    def run(test, outcome="passed"):
        return {"type": "run", "test": test, "outcome": outcome, "duration_ms": 1.0}

    before = [run("x", "skipped"), run("y", "skipped"), run("z", "skipped")]
    after = [run("y", "skipped"), run("w")]
    found = {c.key: c.differences for c in compare(before, after)}
    assert found == {"x": ["only in the first file, with every run skipped"], "y": ["every run skipped in both files"],
                     "z": ["only in the first file, with every run skipped"], "w": ["only in the second file"]}


def test_limits_of_other_number_types_report_like_any_other():
    from decimal import Decimal
    from fractions import Fraction
    from agentverify import CostBudgetError, ExecutionResult, LatencyBudgetError, assert_cost, assert_latency

    result = ExecutionResult.from_dict({"tool_calls": [], "token_usage": {"input_tokens": 1000, "output_tokens": 200}, "total_cost_usd": 0.02, "duration_ms": 600.0})
    with pytest.raises(CostBudgetError):
        assert_cost(result, max_cost_usd=Decimal("0.01"))
    with pytest.raises(CostBudgetError, match="1,200"):
        assert_cost(result, max_tokens=Fraction(100, 1))
    with pytest.raises(LatencyBudgetError):
        assert_latency(result, max_ms=Decimal("500"))



def test_compare_with_every_run_skipped_says_so_without_claiming_one_file(tmp_path, capsys):
    run = {"type": "run", "test": "y", "outcome": "skipped"}
    (tmp_path / "a.jsonl").write_text(json.dumps(run))
    (tmp_path / "b.jsonl").write_text(json.dumps(run))
    assert main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "no test has counted runs in both files" in out and "not compared (test):" in out and "y: every run skipped in both files" in out
    assert "one file only" not in out.split("not compared")[0]


def test_compare_keys_scale_linearly():
    """Thousands of tests compare in well under a second (the keys are looked up, not scanned)."""
    import time

    rows = [{"type": "run", "test": f"t{i}", "group": "g", "outcome": "passed", "duration_ms": 1.0} for i in range(5000)]
    start = time.perf_counter()
    found = compare(rows, [{**r, "outcome": "skipped"} for r in rows])  # every test on one side only: no bootstrap, only the keys
    assert len(found) == 5000 and time.perf_counter() - start < 2
