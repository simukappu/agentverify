"""The ``agentverify`` command: tools that work on cassettes and results without running the tests.

- ``agentverify diff A B``: where two cassettes differ (exit status 1 when they do).
- ``agentverify power RESULTS``: how soon a schedule of checks would find each measured failure.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence


def _diff(args: argparse.Namespace) -> int:
    from agentverify.cassette.diff import cassette_diff

    places = cassette_diff(args.a, args.b, ignore=args.ignore, full=args.all)
    for place in places:
        print(place)
    if not places:
        print("no differences")
    return 1 if places else 0


def _rates(args: argparse.Namespace) -> list[tuple[str, bool, float]]:
    """(label, is an assertion, failure rate) for each summary row of the results file, or the rate given."""
    import json

    if args.failure_rate is not None:
        return [("given", False, args.failure_rate)]
    if args.results is None:
        raise ValueError("give a results file (--agentverify-results) or --failure-rate")
    tests: dict[str, list[tuple[str, bool, float]]] = {}  # each test, then its assertions under it
    with open(args.results, encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if row.get("type") == "summary" and (args.test is None or args.test in row["test"]):
                rows = tests.setdefault(row["test"], [])
                if row.get("assertion"):
                    rows.append((row["assertion"] + (f" [{row['tag']}]" if row.get("tag") else ""), True, 1 - float(row["rate"])))
                else:
                    rows.insert(0, (row["test"], False, 1 - float(row["rate"])))
    return [rate for rows in tests.values() for rate in rows]


def _power(args: argparse.Namespace) -> int:
    import json

    from agentverify.stats import detection_power

    schedules = [(every, runs) for every in args.every or ["30d"] for runs in args.runs or [1]]
    rows = [(label, nested, [detection_power(p, every, runs, args.horizon) for every, runs in schedules]) for label, nested, p in _rates(args)]
    if args.json:
        for label, _, powers in rows:
            print(json.dumps({"subject": label, "schedules": [power.to_dict() for power in powers]}, ensure_ascii=False))
        return 0

    def cell(power) -> str:  # type: ignore[no-untyped-def]
        if power.expected_delay is None:
            return "-"
        delay = f"{power.expected_delay.total_seconds() / 86400:.1f}d"
        return delay if power.miss_probability is None else f"{delay} ({power.miss_probability:.0%})"

    table = [["", "failure rate"] + [f"every {every} x{runs}" for every, runs in schedules]]
    table += [[("  " if nested else "") + label, f"{powers[0].p:.1%}"] + [cell(power) for power in powers] for label, nested, powers in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    print("expected time to find a failure" + ("" if args.horizon is None else f" (in brackets: the chance to miss it in {args.horizon})") + "; -: no failure seen")
    for row in table:
        print("  ".join([row[0].ljust(widths[0])] + [value.rjust(width) for value, width in zip(row[1:], widths[1:])]).rstrip())
    return 0


def parser() -> argparse.ArgumentParser:
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("agentverify")
    except PackageNotFoundError:  # run from a source tree that is not installed
        installed = "(not installed)"
    top = argparse.ArgumentParser(prog="agentverify", description="Work on agentverify cassettes and live-run results.")
    top.add_argument("--version", action="version", version=f"agentverify {installed}")
    commands = top.add_subparsers(dest="command", required=True)

    diff = commands.add_parser("diff", help="where two cassettes differ, without the values", description="List the places where cassette B differs from cassette A, without the values. By default what request matching compares (model, tool names and schemas, system prompt, user text), what drift compares (tool results, message roles, parameters), and the number of interactions; --all adds every other request and response text. Exit status 1 when they differ.")
    diff.add_argument("a", help="the first cassette (the recording)")
    diff.add_argument("b", help="the second cassette (a sample, or a later recording)")
    diff.add_argument("--ignore", action="append", default=[], metavar="GLOB", help="leave out places matching GLOB, as drift_ignore does (repeatable)")
    diff.add_argument("--all", action="store_true", help="compare every request and response text too")
    diff.set_defaults(run=_diff)

    power = commands.add_parser("power", help="how soon a schedule of checks finds each measured failure", description="For each test and assertion in a results file (--agentverify-results), take its failure rate and show how long a schedule of checks takes, on average, to find the failure: checking every EVERY with RUNS runs. With --horizon, also the chance that no check in that time finds it.")
    power.add_argument("results", nargs="?", help="a results file written by --agentverify-results")
    power.add_argument("--failure-rate", type=float, metavar="P", help="use this failure rate instead of a results file")
    power.add_argument("--every", action="append", metavar="DURATION", help="time between checks, such as 30d, 7d, or 12h (repeatable; default 30d)")
    power.add_argument("--runs", action="append", type=int, metavar="N", help="runs per check (repeatable; default 1)")
    power.add_argument("--horizon", metavar="DURATION", help="also show the chance that no check in this time finds the failure")
    power.add_argument("--test", metavar="TEXT", help="only the tests whose id contains TEXT")
    power.add_argument("--json", action="store_true", help="one JSON line per test and assertion")
    power.set_defaults(run=_power)
    return top


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    import yaml

    try:
        return int(args.run(args))
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:  # a file that cannot be read, or is not a cassette or results file
        print(f"agentverify {args.command}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
