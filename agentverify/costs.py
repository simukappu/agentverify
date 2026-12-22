"""Cost per task: what each test or group of tests cost per run and per passed run, where it went, and whether a change brought it down.

Live runs (``--agentverify-live --agentverify-runs=N --agentverify-results=PATH``) write a row per run with its cost, tokens, and time, split by model and between LLM and tool time. This module summarizes those rows (``cost`` rows in the results file, and the session summary), checks the marker's limits (``max_cost_p90=``, ``max_cost_per_pass=``, ``max_duration_p90_ms=``), and compares two results files (``agentverify compare``). Storing runs over time and charting them is left to observability tools. Provisional until 1.1.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

#: The marker's limits on a test's runs, checked after a live session's runs of the test.
LIMITS = ("max_cost_p90", "max_cost_per_pass", "max_duration_p90_ms")


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """The *q*-th percentile (0-100) of *values*, interpolated between the nearest ranks; ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _stats(values: Sequence[float]) -> Optional[dict[str, float]]:
    if not values:
        return None
    return {"mean": sum(values) / len(values), "p50": percentile(values, 50) or 0.0, "p90": percentile(values, 90) or 0.0, "max": max(values), "total": sum(values)}


def _counted(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row.get("type") == "run" and row.get("outcome") != "skipped"]


def _cost_row(test: Optional[str], group: Optional[str], runs: list[Mapping[str, Any]], prices: Optional[str]) -> dict[str, Any]:
    costs = [row["cost_usd"] for row in runs if isinstance(row.get("cost_usd"), (int, float))]
    passed = sum(row.get("outcome") == "passed" for row in runs)
    priced = len(costs) == len(runs)  # a total over some runs only would understate the cost
    models: dict[str, dict[str, float]] = {}
    for row in runs:
        for model, part in (row.get("by_model") or {}).items():
            into = models.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, "cost_usd": 0.0})
            for key in into:
                value = part.get(key)
                if value is None and key in part:  # unknown in one run: unknown for the whole, never the sum of the others
                    into[key] = None  # type: ignore[assignment]
                elif isinstance(value, (int, float)) and into[key] is not None:
                    into[key] += value
    unpriced = sorted({model for row in runs for model in row.get("unpriced") or []})
    return {
        "type": "cost", "test": test, "group": group, "runs": len(runs), "passed": passed, "prices": prices,
        "cost_usd": _stats(costs) if priced else None,
        "cost_per_pass": (sum(costs) / passed if passed else None) if priced and costs else None,
        "tokens": _stats([c for c in (_run_tokens(row) for row in runs) if c is not None]) if all(_run_tokens(row) is not None for row in runs) else None,
        "duration_ms": _stats([float(row.get("duration_ms") or 0.0) for row in runs]),
        "llm_ms": _stats([float(row["llm_ms"]) for row in runs if isinstance(row.get("llm_ms"), (int, float))]),
        "tool_ms": _stats([float(row["tool_ms"]) for row in runs if isinstance(row.get("tool_ms"), (int, float))]),
        "by_model": models,
        "unpriced": unpriced,
    }


def cost_rows(rows: Sequence[Mapping[str, Any]], prices: Optional[str] = None) -> list[dict[str, Any]]:
    """A ``cost`` row per test and per group (``agentverify(group=...)``), over the runs that did not skip."""
    runs = _counted(rows)
    tests: dict[str, list[Mapping[str, Any]]] = {}
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in runs:
        tests.setdefault(row["test"], []).append(row)
        if row.get("group"):
            groups.setdefault(row["group"], []).append(row)
    return [_cost_row(test, None, mine, prices) for test, mine in tests.items()] + [_cost_row(None, group, mine, prices) for group, mine in groups.items()]


def usd_places(*values: Optional[float]) -> int:
    """Decimal places for USD amounts: at least four, and two significant digits for the smallest of *values* (up to eight)."""
    small = [abs(v) for v in values if v]
    return min(8, max(4, 1 - math.floor(math.log10(min(small))))) if small else 4


def _usd(value: float) -> str:
    return f"${value:.{usd_places(value)}f}"


def over_limits(row: Mapping[str, Any], limits: Mapping[str, float]) -> list[str]:
    """The marker's limits a test's ``cost`` row is over, as lines for the test's failure; a limit it cannot check (no price) is a line too."""
    lines: list[str] = []
    checks: dict[str, tuple[Optional[float], str]] = {
        "max_cost_p90": ((row.get("cost_usd") or {}).get("p90"), "cost per run p90 {}"),
        "max_cost_per_pass": (row.get("cost_per_pass"), "cost per passed run {}"),
        "max_duration_p90_ms": ((row.get("duration_ms") or {}).get("p90"), "time per run p90 {} ms"),
    }
    for name, limit in limits.items():
        value, label = checks[name]
        if value is None:
            if name == "max_cost_per_pass" and row.get("cost_usd") and not row.get("passed"):
                why = "no passed run"
            elif name.startswith("max_cost"):
                why = "no price for " + ", ".join(row.get("unpriced") or ["these runs"])
            else:
                why = "no time recorded"
            lines.append(f"{name}={limit}: cannot be checked ({why})")
        elif value > limit:
            lines.append(f"{name}={limit}: {label.format(f'{value:.0f}' if name.endswith('_ms') else _usd(value))} is over it")
    return lines


def summary_line(row: Mapping[str, Any]) -> str:
    """One line for the session summary: cost per run, per passed run, and time."""
    parts: list[str] = []
    cost = row.get("cost_usd")
    if cost:
        parts.append(f"cost per run p50 {_usd(cost['p50'])} p90 {_usd(cost['p90'])}")
        parts.append(f"per pass {_usd(row['cost_per_pass'])}" if row.get("cost_per_pass") is not None else "per pass - (no passed run)")
    elif row.get("unpriced"):
        parts.append("cost - (no price for " + ", ".join(row["unpriced"]) + ")")
    time = row.get("duration_ms")
    if time:
        split = ""
        if row.get("llm_ms") and row.get("tool_ms"):
            split = f" (LLM {row['llm_ms']['p50'] / 1000:.1f}s, tools {row['tool_ms']['p50'] / 1000:.1f}s)"
        parts.append(f"time p50 {time['p50'] / 1000:.1f}s{split}")
    return " · ".join(parts)


# --- compare -------------------------------------------------------------------

_RESAMPLES = 2000
_SEED = 20261220


@dataclass
class Change:
    """How one measure changed between two sets of runs: before, after, the change, and its 95% interval (bootstrap over the runs)."""

    measure: str
    before: Optional[float]
    after: Optional[float]
    low: Optional[float] = None
    high: Optional[float] = None

    @property
    def change(self) -> Optional[float]:
        return None if self.before is None or self.after is None else self.after - self.before

    @property
    def verdict(self) -> str:
        """``lower``, ``higher``, ``no clear change`` (the interval holds zero, or it could not be measured), or ``not in both`` (one side has no value, such as no price)."""
        if self.before is None or self.after is None:
            return "not in both"
        if self.low is None or self.high is None:
            return "no clear change"
        return "lower" if self.high < 0 else "higher" if self.low > 0 else "no clear change"

    def to_dict(self) -> dict[str, Any]:
        return {"measure": self.measure, "before": self.before, "after": self.after, "change": self.change, "low": self.low, "high": self.high, "verdict": self.verdict}


@dataclass
class Comparison:
    """The changes for one test or group, the models' share before and after, and how the runs compared differ (*differences*: tests on one side only, a test's number of runs, skipped runs), which can move a rate with nothing else changed."""

    key: str
    runs: tuple[int, int]
    changes: list[Change] = field(default_factory=list)
    by_model: dict[str, tuple[Optional[float], Optional[float]]] = field(default_factory=dict)
    differences: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "runs": list(self.runs), "changes": [c.to_dict() for c in self.changes], "by_model_cost_usd": {m: list(v) for m, v in self.by_model.items()}, "differences": list(self.differences)}


_Tally = dict[str, tuple[dict[str, int], int]]


def _tallies(rows: Sequence[Mapping[str, Any]], by: str) -> _Tally:
    """For each key: the counted runs of each test in it, and the skipped runs. One pass over the rows."""
    found: _Tally = {}
    for row in rows:
        key = row.get(by)
        if row.get("type") != "run" or not key:
            continue
        counts, skipped = found.get(key, ({}, 0))
        if row.get("outcome") == "skipped":
            skipped += 1
        else:
            counts[str(row.get("test"))] = counts.get(str(row.get("test")), 0) + 1
        found[key] = (counts, skipped)
    return found


def _differences(before: _Tally, after: _Tally, by: str, key: str) -> list[str]:
    """What differs between the runs of *key* on the two sides, besides the outcomes."""
    (first, skipped_first), (second, skipped_second) = before.get(key, ({}, 0)), after.get(key, ({}, 0))
    lines: list[str] = []
    for test in sorted(set(first) | set(second)):
        a, b = first.get(test, 0), second.get(test, 0)
        if a != b:
            label = "" if by == "test" else f"{test}: "
            lines.append(f"{label}{a} runs -> {b} runs" if a and b else f"{label}{'only before' if a else 'only after'} ({a or b} runs)")
    if skipped_first or skipped_second:
        lines.append(f"skipped runs, left out: {skipped_first} -> {skipped_second}")
    return lines


def _pass_rate(runs: Sequence[Mapping[str, Any]]) -> Optional[float]:
    return sum(r.get("outcome") == "passed" for r in runs) / len(runs) if runs else None


def _mean_of(key: str) -> Callable[[Sequence[Mapping[str, Any]]], Optional[float]]:
    def measure(runs: Sequence[Mapping[str, Any]]) -> Optional[float]:
        values = [float(r[key]) for r in runs if isinstance(r.get(key), (int, float))]
        return sum(values) / len(values) if values and len(values) == len(runs) else None

    return measure


def _per_pass(runs: Sequence[Mapping[str, Any]]) -> Optional[float]:
    costs = [r.get("cost_usd") for r in runs]
    passed = sum(r.get("outcome") == "passed" for r in runs)
    if not runs or not passed or not all(isinstance(c, (int, float)) for c in costs):
        return None
    return sum(costs) / passed  # type: ignore[arg-type]


def _run_tokens(run: Mapping[str, Any]) -> Optional[int]:
    """A run's input and output tokens; None when a call reported no usage (null in the results file)."""
    inputs, outputs = run.get("input_tokens", 0), run.get("output_tokens", 0)
    return None if inputs is None or outputs is None else inputs + outputs


def _tokens(runs: Sequence[Mapping[str, Any]]) -> Optional[float]:
    counts = [_run_tokens(r) for r in runs]
    return sum(c for c in counts if c is not None) / len(runs) if runs and None not in counts else None


MEASURES: list[tuple[str, Callable[[Sequence[Mapping[str, Any]]], Optional[float]]]] = [
    ("pass rate", _pass_rate),
    ("cost per run (USD)", _mean_of("cost_usd")),
    ("cost per pass (USD)", _per_pass),
    ("time per run (ms)", _mean_of("duration_ms")),
    ("LLM time per run (ms)", _mean_of("llm_ms")),
    ("tool time per run (ms)", _mean_of("tool_ms")),
    ("tokens per run", _tokens),
]


def _interval(before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]], measure: Callable[[Sequence[Mapping[str, Any]]], Optional[float]], rng: random.Random) -> tuple[Optional[float], Optional[float]]:
    """The 95% bootstrap interval of measure(after) - measure(before), resampling the runs of each side."""
    differences: list[float] = []
    for _ in range(_RESAMPLES):
        a = measure([rng.choice(before) for _ in before])
        b = measure([rng.choice(after) for _ in after])
        if a is not None and b is not None:
            differences.append(b - a)
    if len(differences) < _RESAMPLES * 0.9:  # too many resamples could not be measured (no passed run in them)
        return None, None
    return percentile(differences, 2.5), percentile(differences, 97.5)


def read_results(path: Union[str, Path]) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def prices_of(rows: Sequence[Mapping[str, Any]]) -> Optional[str]:
    return next((row.get("prices") for row in rows if row.get("type") == "cost" and row.get("prices")), None)


def compare(before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]], by: str = "test") -> list[Comparison]:
    """For each test (or group) in both sets of rows, how each measure changed, with a 95% interval; the same rows always give the same intervals. A test or group in one set only comes last, with no changes and a difference that says which."""
    if by not in ("test", "group"):
        raise ValueError(f"compare by 'test' or 'group', got {by!r}")

    def grouped(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
        found: dict[str, list[Mapping[str, Any]]] = {}
        for row in _counted(rows):
            key = row.get(by)
            if key:
                found.setdefault(key, []).append(row)
        return found

    a, b = grouped(before), grouped(after)
    tallies = (_tallies(before, by), _tallies(after, by))
    comparisons: list[Comparison] = []
    for key in [k for k in a if k in b]:
        rng = random.Random(f"{_SEED}:{key}")
        comparison = Comparison(key, (len(a[key]), len(b[key])), differences=_differences(tallies[0], tallies[1], by, key))
        for name, measure in MEASURES:
            first, second = measure(a[key]), measure(b[key])
            if first is None and second is None:
                continue
            low, high = _interval(a[key], b[key], measure, rng) if first is not None and second is not None else (None, None)
            comparison.changes.append(Change(name, first, second, low, high))
        for side, rows in ((0, a[key]), (1, b[key])):
            unknown: set[str] = set()  # a model whose cost is unknown in a run has no mean over the runs: a part is not the whole
            for row in rows:
                for model, part in (row.get("by_model") or {}).items():
                    entry = list(comparison.by_model.get(model, (None, None)))
                    cost = part.get("cost_usd")
                    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                        entry[side] = (entry[side] or 0.0) + cost / len(rows)
                    else:
                        unknown.add(model)
                    comparison.by_model[model] = (entry[0], entry[1])
            for model in unknown:
                entry = list(comparison.by_model[model])
                entry[side] = None
                comparison.by_model[model] = (entry[0], entry[1])
        comparisons.append(comparison)
    # A test or group on one side only is listed too, with no changes: dropping it silently would hide that the set changed.
    def keys(rows: Sequence[Mapping[str, Any]]) -> dict[str, None]:
        """The keys with a run row, skipped ones too, in order (a dict, so a lookup is not a scan)."""
        return dict.fromkeys(row[by] for row in rows if row.get("type") == "run" and row.get(by))

    first_keys, second_keys = keys(before), keys(after)

    def state(counted: dict[str, list[Mapping[str, Any]]], seen: dict[str, None], key: str) -> str:
        return "counted" if key in counted else "skipped" if key in seen else "absent"

    # Every key with a run row, skipped ones too: a test whose runs were all skipped is listed, not dropped.
    listed = {c.key for c in comparisons}
    for key in first_keys | second_keys:
        if key in listed:
            continue
        runs = (len(a.get(key, [])), len(b.get(key, [])))
        first, second = state(a, first_keys, key), state(b, second_keys, key)
        if "counted" in (first, second):
            side, other = ("first", second) if first == "counted" else ("second", first)
            why = f"only in the {side} file" if other == "absent" else f"every run skipped in the {'second' if side == 'first' else 'first'} file"
        elif first == second == "skipped":
            why = "every run skipped in both files"
        else:
            why = f"only in the {'first' if first == 'skipped' else 'second'} file, with every run skipped"
        comparisons.append(Comparison(key, runs, differences=[why]))
    return comparisons
