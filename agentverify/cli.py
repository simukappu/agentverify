"""The ``agentverify`` command: tools that work on cassettes and results without running the tests.

- ``agentverify diff A B``: where two cassettes differ (exit status 1 when they do).
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence


def _diff(args: argparse.Namespace) -> int:
    from agentverify.cassette.diff import cassette_diff

    places = cassette_diff(args.a, args.b, ignore=args.ignore, everything=args.all)
    for place in places:
        print(place)
    if not places:
        print("no differences")
    return 1 if places else 0


def parser() -> argparse.ArgumentParser:
    from importlib.metadata import version

    top = argparse.ArgumentParser(prog="agentverify", description="Work on agentverify cassettes and live-run results.")
    top.add_argument("--version", action="version", version=f"agentverify {version('agentverify')}")
    commands = top.add_subparsers(dest="command", required=True)

    diff = commands.add_parser("diff", help="where two cassettes differ, without the values", description="List the places where cassette B differs from cassette A, without the values. By default the places drift compares (tool results, message roles, parameters) and the number of interactions; --all adds every request and response text. Exit status 1 when they differ.")
    diff.add_argument("a", help="the first cassette (the recording)")
    diff.add_argument("b", help="the second cassette (a sample, or a later recording)")
    diff.add_argument("--ignore", action="append", default=[], metavar="GLOB", help="leave out places matching GLOB, as drift_ignore does (repeatable)")
    diff.add_argument("--all", action="store_true", help="compare every request and response text too")
    diff.set_defaults(run=_diff)
    return top


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    try:
        return int(args.run(args))
    except (OSError, ValueError) as exc:  # a file that cannot be read, or is not a cassette or results file
        print(f"agentverify {args.command}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
