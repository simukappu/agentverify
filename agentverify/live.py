"""Run a test several times against the live model and judge it by its pass rate.

A test marked ``@pytest.mark.agentverify(runs=5, min_pass_rate=0.8)`` runs once as usual (replaying its cassette). With ``--agentverify-live`` it runs *runs* times instead, with every ``cassette`` calling the real model and tools and saving nothing, and passes when at least ``min_pass_rate`` of the runs pass. The assertions are the test's own; no judge model is involved. ``--agentverify-runs=K`` gives the same to every test that uses the ``cassette`` fixture and has no ``runs=``.

Each run is a full run of the test: its function-scoped fixtures are set up and torn down again, and async test plugins (pytest-asyncio, anyio) run it as they would once. A run that skips does not count toward the rate. During a run, agentverify's assertions record their outcome instead of stopping the test (``agentverify._checks``), so each one is judged on every run.

``--agentverify-samples=DIR`` saves each run's cassettes, and ``--agentverify-results=PATH`` writes every run and assertion, with pass rates, as JSON Lines.
"""

from __future__ import annotations

from types import SimpleNamespace

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest

from agentverify import _checks
from agentverify.stats import pass_at_k, pass_hat_k, wilson

# (test id, passed runs, counted runs, required rate, failed runs) for the summary, gathered from the
# reports so it works under pytest-xdist too.
_live_results: list[tuple[str, int, int, float, list[str]]] = []
_PROPERTY = "agentverify_live"
_RESULTS_PROPERTY = "agentverify_live_results"
# The rows of --agentverify-results, gathered from the reports like _live_results.
_result_rows: list[dict[str, Any]] = []
_OPTIONS = ("--agentverify-runs", "--agentverify-max-calls", "--agentverify-max-tokens", "--agentverify-samples", "--agentverify-results")
# What this process's live runs have used, for --agentverify-max-calls / --agentverify-max-tokens.
_spent = {"calls": 0, "tokens": 0}


@dataclass
class _Run:
    """The live run in progress: its number and the cassettes the test opened."""

    number: int
    recorders: list[Any] = field(default_factory=list)


_current: Optional[_Run] = None


def current_run() -> Optional[_Run]:
    return _current


def check_options(config: Any) -> None:
    """The live-run options need --agentverify-live; without it they would do nothing."""
    if not config.getoption("--agentverify-live", default=False):
        given = [name for name in _OPTIONS if config.getoption(name, default=None) is not None]
        if given:
            raise pytest.UsageError(f"{', '.join(given)} need --agentverify-live")
    for name in ("--agentverify-runs", "--agentverify-max-calls", "--agentverify-max-tokens"):
        value = config.getoption(name, default=None)
        if value is not None and value < 1:
            raise pytest.UsageError(f"{name} must be a positive integer, got {value}")
    _spent.update(calls=0, tokens=0)


def _over_budget(config: Any) -> Optional[str]:
    """Why no more live runs may start, or None while the session is within its budget."""
    for name, key, unit in (("--agentverify-max-calls", "calls", "LLM calls"), ("--agentverify-max-tokens", "tokens", "tokens")):
        limit = config.getoption(name, default=None)
        if limit is not None and _spent[key] >= limit:
            return f"the live-run budget of {limit} {unit} is spent ({_spent[key]} used)"
    return None


def live_settings(item: Any) -> tuple[int, float] | None:
    """The (runs, min_pass_rate) a live session applies to *item*, or None to run it as usual."""
    if not item.config.getoption("--agentverify-live", default=False):
        return None
    # The nearest agentverify marker that sets runs; a bare marker on the function does not hide one on its class or module.
    marker = next((m for m in item.iter_markers("agentverify") if "runs" in m.kwargs), None)
    if marker is not None:
        runs = marker.kwargs["runs"]
    else:  # --agentverify-runs, for a test that uses the cassette fixture
        runs = item.config.getoption("--agentverify-runs", default=None)
        if runs is None or "cassette" not in getattr(item, "fixturenames", ()):
            return None
        marker = next(item.iter_markers("agentverify"), None)
    min_pass_rate = marker.kwargs.get("min_pass_rate", 1.0) if marker is not None else 1.0
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise pytest.UsageError(f"{item.nodeid}: agentverify(runs=...) must be a positive integer, got {runs!r}")
    if isinstance(min_pass_rate, bool) or not isinstance(min_pass_rate, (int, float)) or not 0 <= min_pass_rate <= 1:
        raise pytest.UsageError(f"{item.nodeid}: agentverify(min_pass_rate=...) must be between 0 and 1, got {min_pass_rate!r}")
    return runs, float(min_pass_rate)


def _first_line(report: Any) -> str:
    text = str(getattr(report, "longreprtext", "") or "").strip().splitlines()
    error = next((line for line in text if line.startswith("E ")), text[-1] if text else "")
    return error.removeprefix("E").strip()


def _collects(item: Any) -> bool:
    """Whether the assertions of *item* record their outcome on live runs; ``agentverify(collect=False)`` keeps them raising (a test that checks an assertion fails)."""
    marker = next((m for m in item.iter_markers("agentverify") if "collect" in m.kwargs), None)
    if marker is None:
        return True
    if not isinstance(marker.kwargs["collect"], bool):
        raise pytest.UsageError(f"{item.nodeid}: agentverify(collect=...) must be True or False, got {marker.kwargs['collect']!r}")
    return marker.kwargs["collect"]


def _error_line(error: Any) -> str:
    return next((line.strip() for line in str(error).splitlines() if line.strip()), type(error).__name__)


def run_protocol(item: Any, nextitem: Any) -> bool | None:
    """Run *item* repeatedly when the live settings apply, and log one combined outcome; True when handled here."""
    global _current
    settings = live_settings(item)
    if settings is None:
        return None
    from _pytest.runner import runtestprotocol

    runs, min_pass_rate = settings
    group, limits = cost_settings(item)
    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    passed, counted, failures = 0, 0, []
    reports: list[Any] = []
    rows: list[dict[str, Any]] = []
    executed = 0
    for run in range(1, runs + 1):
        stop = _over_budget(item.config)
        if stop is not None:  # the remaining runs do not call the model
            rows.extend({"type": "run", "test": item.nodeid, "group": group, "run": n, "outcome": "skipped", "error": stop, "models": [], "response_models": [], "input_tokens": 0, "output_tokens": 0, "cost_usd": None, "duration_ms": 0.0, "samples": []} for n in range(run, runs + 1))
            failures.append(f"runs {run}-{runs} skipped: {stop}" if run < runs else f"run {run} skipped: {stop}")
            if executed == 0:  # nothing ran: report the test as skipped, without running it
                item.add_marker(pytest.mark.skip(reason=f"agentverify: {stop}"))
                reports = runtestprotocol(item, nextitem=nextitem, log=False)
            break
        if executed:
            item._initrequest()  # fresh fixtures for the next run, as pytest-rerunfailures does
        executed += 1
        state = _current = _Run(run)
        collector = _checks.start() if _collects(item) else _checks.Collector()
        try:
            reports = runtestprotocol(item, nextitem=nextitem, log=False)
        finally:
            _checks.stop()
            _current = None
        row = _run_row(item.nodeid, run, "passed", None, state, group)
        _spent["calls"] += sum(len(recorder._interactions) for recorder in state.recorders)
        _spent["tokens"] += _known_tokens(state)  # the budget counts what was reported, even when a call reported nothing
        failed = next((r for r in reports if r.failed), None)
        error = _first_line(failed) if failed is not None else None
        if failed is None and collector.failed:  # assertions that recorded a failure instead of raising
            error = "; ".join(f"{check.assertion}: {_error_line(check.error)}" for check in collector.failed)
        skipped = any(r.skipped for r in reports) and failed is None and not collector.failed
        rows.append({**row, "outcome": "skipped" if skipped else "failed" if error else "passed", "error": error})
        rows.extend({"type": "assert", "test": item.nodeid, "run": run, "assertion": c.assertion, "tag": c.tag, "passed": c.passed, "error": None if c.passed else _error_line(c.error)} for c in collector.checks)
        if skipped:
            continue
        counted += 1
        if error is None:
            passed += 1
        else:
            failures.append(f"run {run}: {error}")
    over: list[str] = []
    if counted and limits:
        from agentverify.costs import cost_rows, over_limits

        mine = next(r for r in cost_rows(rows) if r["test"] == item.nodeid)
        over = over_limits(mine, limits)
    if counted:
        reports = _verdict(reports, passed, counted, min_pass_rate, failures, over)
    else:  # every run skipped: the last run's skip stands
        skipped_report = next(r for r in reports if r.skipped)
        skipped_report.user_properties.append((_PROPERTY, (0, 0, min_pass_rate, failures)))
    last = next(r for r in reports if r.when == "call" or r.skipped)
    last.user_properties.append((_RESULTS_PROPERTY, rows))
    for report in reports:
        item.ihook.pytest_runtest_logreport(report=report)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True


def _known_tokens(state: _Run) -> int:
    """The input and output tokens the run's calls reported."""
    return sum(r.token_usage.input_tokens + r.token_usage.output_tokens for recorder in state.recorders for _, r in recorder._interactions if r.token_usage is not None)


def _run_row(test: str, run: int, outcome: str, error: Optional[str], state: _Run, group: Optional[str] = None) -> dict[str, Any]:
    """One run of a test: its outcome, and the models, tokens, cost, time, and samples of the cassettes it opened, with the cost and tokens by model and the time split between LLM calls and tools."""
    from agentverify.cassette.recorder import _model_of, priced_call

    models: list[str] = []
    answered: list[str] = []
    input_tokens = output_tokens = cache_read = cache_write = 0
    usage_unknown = False
    duration = llm_ms = tool_ms = 0.0
    llm_calls = tool_calls = 0
    cost: Optional[float] = 0.0
    by_model: dict[str, dict[str, Any]] = {}
    unpriced: list[str] = []
    samples: list[str] = []
    for recorder in state.recorders:
        for request, response in recorder._interactions:
            llm_calls += 1
            if request.model and request.model not in models:
                models.append(request.model)
            version = response.raw_metadata.get("model")
            if version and version not in answered:
                answered.append(version)
            llm_ms += response.elapsed_ms or 0.0
            usage = response.token_usage
            if usage is None:  # a call that reported no usage is not free: the run's cost is not known, nor its model's
                cost = None
                label = f"{_model_of(request, response) or 'unknown'} (no usage reported)"
                if label not in unpriced:
                    unpriced.append(label)
                part = by_model.setdefault(_model_of(request, response) or "unknown", {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, "cost_usd": 0.0})
                part["calls"] += 1
                part["cost_usd"] = None
                part["usage_unknown"] = True
                usage_unknown = True
                continue
            input_tokens += usage.input_tokens
            output_tokens += usage.output_tokens
            cache_read += usage.cache_read_tokens
            cache_write += usage.cache_write_tokens
            model = _model_of(request, response) or "unknown"
            part = by_model.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, "cost_usd": 0.0})
            part["calls"] += 1
            part["input_tokens"] += usage.input_tokens
            part["output_tokens"] += usage.output_tokens
            part["cache_read_tokens"] += usage.cache_read_tokens
            part["cache_write_tokens"] += usage.cache_write_tokens
            spent = priced_call(request, response)
            if spent is None:
                part["cost_usd"] = None
                cost = None
                if model not in unpriced:
                    unpriced.append(model)
            else:
                part["cost_usd"] = None if part["cost_usd"] is None else part["cost_usd"] + spent
                cost = None if cost is None else cost + spent
        session = getattr(recorder, "_tool_session", None)
        for execution in session.recorded if session is not None else []:
            tool_calls += 1
            tool_ms += execution.elapsed_ms or 0.0
        duration += recorder._duration_ms or 0.0
        if recorder.sample is not None and recorder.cassette_path.exists():
            samples.append(str(recorder.cassette_path))
    # A call that reported no usage leaves the token counts unknown too (null), never the sum of the others.
    for part in by_model.values():
        if part.pop("usage_unknown", False):
            part.update(input_tokens=None, output_tokens=None, cache_read_tokens=None, cache_write_tokens=None)
    known = not usage_unknown
    return {
        "type": "run", "test": test, "group": group, "run": run, "outcome": outcome, "error": error,
        "models": models, "response_models": answered, "input_tokens": input_tokens if known else None, "output_tokens": output_tokens if known else None,
        "cache_read_tokens": cache_read if known else None, "cache_write_tokens": cache_write if known else None,
        "cost_usd": cost, "unpriced": unpriced,  # 0.0 for a run that made no LLM call
        "llm_calls": llm_calls, "tool_calls": tool_calls,
        "duration_ms": round(duration, 1), "llm_ms": round(llm_ms, 1), "tool_ms": round(tool_ms, 1),
        "by_model": by_model, "samples": samples,
    }


def cost_settings(item: Any) -> tuple[Optional[str], dict[str, float]]:
    """The ``group=`` and the cost and time limits (``max_cost_p90=``, ``max_cost_per_pass=``, ``max_duration_p90_ms=``) the nearest agentverify marker gives *item*."""
    from agentverify.costs import LIMITS

    group: Optional[str] = None
    limits: dict[str, float] = {}
    for marker in item.iter_markers("agentverify"):
        if group is None and marker.kwargs.get("group") is not None:  # an explicit None is the default: no group
            group = marker.kwargs["group"]
            if not isinstance(group, str) or not group:
                raise pytest.UsageError(f"{item.nodeid}: agentverify(group=...) must be non-empty text, got {group!r}")
        for name in LIMITS:
            if marker.kwargs.get(name) is not None and name not in limits:  # an explicit None is the default: no limit
                value = marker.kwargs[name]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise pytest.UsageError(f"{item.nodeid}: agentverify({name}=...) must be a positive number, got {value!r}")
                limits[name] = float(value)
    return group, limits


def _verdict(reports: list[Any], passed: int, counted: int, min_pass_rate: float, failures: list[str], over: Sequence[str] = ()) -> list[Any]:
    """The last run's reports, with its setup and teardown passed (a failure or skip there is one of the runs) and its call carrying the combined outcome.

    Every run's failures are in the verdict already, so the last run's own setup or teardown failure is not reported again.
    """
    import copy

    setup = next(r for r in reports if r.when == "setup")
    call = next((r for r in reports if r.when == "call"), None)
    if call is None:  # the last run failed in setup: its verdict goes on a call report of its own
        call = copy.copy(setup)
        call.when, call.sections, call.user_properties = "call", [], list(setup.user_properties)
    call.user_properties.append((_PROPERTY, (passed, counted, min_pass_rate, [*failures, *over])))
    if passed / counted >= min_pass_rate and not over:
        call.outcome, call.longrepr = "passed", None
    else:
        call.outcome = "failed"
        head = f"passed {passed} of {counted} live runs ({passed / counted:.0%})" + (f", below the required {min_pass_rate:.0%}" if passed / counted < min_pass_rate else "")
        call.longrepr = head + "".join(f"\n  {line}" for line in [*over, *failures])
    for report in reports:
        if report.when != "call" and not report.passed:
            report.outcome, report.longrepr = "passed", None
    return [setup, call, *(r for r in reports if r.when == "teardown")]


def collect(report: Any) -> None:
    for name, value in getattr(report, "user_properties", []):
        if name == _PROPERTY:
            passed, counted, required, failures = value
            _live_results.append((report.nodeid, passed, counted, required, list(failures)))
        elif name == _RESULTS_PROPERTY:
            _result_rows.extend(dict(row) for row in value)


def summary(terminalreporter: Any) -> None:
    if not _live_results:
        return
    terminalreporter.section("agentverify: live runs")
    from agentverify._terminal import printable
    from agentverify.costs import cost_rows, summary_line

    write_line = terminalreporter.write_line
    # Model names come from the provider's responses, and test ids and assertion names from the tests: no escape sequences.
    terminalreporter = SimpleNamespace(write_line=lambda line, **markup: write_line(printable(line), **markup))

    assertions = [row for row in summarize(_result_rows) if row["assertion"] is not None]
    costs = cost_rows(_result_rows)
    for test_id, passed, counted, required, failures in _live_results:
        rate = f"{passed / counted:.0%}" if counted else "no runs counted"
        terminalreporter.write_line(f"{test_id}: {passed}/{counted} passed ({rate}), required {required:.0%}")
        mine = [(row["assertion"] + (f" [{row['tag']}]" if row["tag"] else ""), row) for row in assertions if row["test"] == test_id]
        width = max((len(label) for label, _ in mine), default=0)
        for label, row in mine:  # each assertion's own pass rate, over the runs that reached it
            terminalreporter.write_line(f"  {label:<{width}}  {row['passed']}/{row['runs']}", red=row["passed"] < row["runs"], green=row["passed"] == row["runs"])
        line = next((summary_line(row) for row in costs if row["test"] == test_id), "")
        if line:
            terminalreporter.write_line(f"  {line}")
        for failure in failures:
            terminalreporter.write_line(f"  {failure}")
    for row in costs:
        if row["group"] is not None:
            line = summary_line(row)
            terminalreporter.write_line(f"group {row['group']}: {row['passed']}/{row['runs']} passed" + (f" · {line}" if line else ""))
    _live_results.clear()
    _result_rows.clear()


def _summary_row(test: str, assertion: Optional[str], tag: Optional[str], passed: int, n: int) -> dict[str, Any]:
    low, high = wilson(passed, n)
    return {
        "type": "summary", "test": test, "assertion": assertion, "tag": tag, "passed": passed, "runs": n,
        "rate": passed / n, "wilson_low": round(low, 4), "wilson_high": round(high, 4),
        "pass_at_k": {str(k): round(pass_at_k(passed, n, k), 4) for k in range(1, n + 1)},
        "pass_hat_k": {str(k): round(pass_hat_k(passed, n, k), 4) for k in range(1, n + 1)},
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A summary row per test (its runs that did not skip) and per assertion of the test (the runs that reached it)."""
    tests: dict[str, list[bool]] = {}
    asserts: dict[tuple[str, str], tuple[list[bool], list[Optional[str]]]] = {}
    for row in rows:
        if row["type"] == "run" and row["outcome"] != "skipped":
            tests.setdefault(row["test"], []).append(row["outcome"] == "passed")
        elif row["type"] == "assert":
            outcomes, tags = asserts.setdefault((row["test"], row["assertion"]), ([], []))
            outcomes.append(bool(row["passed"]))
            tags.append(row["tag"])
    summary_rows = [_summary_row(test, None, None, sum(outcomes), len(outcomes)) for test, outcomes in tests.items()]
    for (test, assertion), (outcomes, tags) in asserts.items():
        tag = next((t for t in tags if t is not None), None)
        summary_rows.append(_summary_row(test, assertion, tag, sum(outcomes), len(outcomes)))
    return summary_rows


def write_results(config: Any) -> None:
    """Write --agentverify-results: the run and assertion rows, then the summary rows."""
    path = config.getoption("--agentverify-results", default=None)
    rows = sorted(_result_rows, key=lambda r: (r["test"], r["run"], r["type"] != "run"))  # the terminal summary uses them after, and clears them
    if path is None or hasattr(config, "workerinput"):  # pytest-xdist workers send their rows to the controller
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    from agentverify.costs import cost_rows
    from agentverify.pricing import session_prices

    with target.open("w", encoding="utf-8") as out:
        for row in rows + summarize(rows) + cost_rows(rows, session_prices().source):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_path(directory: str, cassette_path: Path, test_file: Path, test_name: str, root: Path, run: int) -> Path:
    """Where run *run* of a test's cassette is saved: ``DIR/<test file from root, no suffix>/<test name>/<cassette name>.sample-<run><suffix>``, so tests that share a cassette keep their own samples."""
    try:
        where = test_file.resolve().relative_to(root.resolve()).with_suffix("")
    except ValueError:  # a test file outside the rootdir
        where = Path(test_file.stem)
    name = re.sub(r"[^\w.\-\[\]=,]", "_", test_name)
    return Path(directory) / where / name / f"{cassette_path.stem}.sample-{run}{cassette_path.suffix}"
