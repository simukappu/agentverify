"""pytest plugin entry point for agentverify.

Registers the ``agentverify`` marker, the ``--cassette-mode`` CLI option, and auto-loads fixtures when the plugin is discovered via the ``pytest11`` entry point.
"""

from pathlib import Path

import pytest

from agentverify._terminal import printable
from agentverify.fixtures import cassette  # noqa: F401 — auto-register fixture


def pytest_addoption(parser):  # type: ignore[no-untyped-def]
    """Add the cassette and live-run command-line options and the ``agentverify_cassette_max_age`` ini setting."""
    parser.addoption(
        "--cassette-mode",
        default=None,
        choices=["auto", "record", "replay", "record-missing", "record-stale"],
        help="Override cassette mode for all tests (auto, record, replay, record-missing, record-stale).",
    )
    parser.addoption(
        "--no-cassette-match-requests",
        action="store_true",
        default=False,
        help="Disable request matching during cassette replay.",
    )
    parser.addoption(
        "--cassette-max-age",
        default=None,
        help="Fail replaying cassettes recorded longer ago than this (e.g. 30d, 12h). Overrides the agentverify_cassette_max_age ini setting.",
    )
    parser.addoption(
        "--cassette-expired",
        default=None,
        choices=["error", "warn"],
        help="What replaying an expired cassette does: error (default) or warn.",
    )
    parser.addoption(
        "--cassette-report",
        action="store_true",
        default=False,
        help="List the cassettes next to the collected tests (recorded when, with which model, expired or not) instead of running the tests.",
    )
    parser.addoption(
        "--cassette-drift",
        default=None,
        choices=["off", "warn", "fail"],
        help="Compare replayed tool results, messages, and parameters with the recording: off (default), warn, or fail. Overrides the agentverify_cassette_drift ini setting.",
    )
    parser.addini(
        "agentverify_before_write",
        default="",
        help="A function (module:function) every cassette is given to before it is written: record, record-missing, record-stale, and live-run samples. Raising stops the write.",
    )
    parser.addini(
        "agentverify_cassette_drift",
        default="",
        help="Compare replayed tool results, messages, and parameters with the recording: off (default), warn, or fail.",
    )
    parser.addini(
        "agentverify_cassette_max_age",
        default="",
        help="Fail replaying cassettes recorded longer ago than this (e.g. 30d). Empty: no limit.",
    )
    parser.addoption(
        "--agentverify-live",
        action="store_true",
        default=False,
        help="Run tests marked agentverify(runs=N, min_pass_rate=R) N times against the live model, saving no cassettes.",
    )
    parser.addoption(
        "--agentverify-runs",
        type=int,
        default=None,
        help="With --agentverify-live, also run every test that uses the cassette fixture this many times (a runs= marker takes precedence).",
    )
    parser.addoption(
        "--agentverify-max-calls",
        type=int,
        default=None,
        metavar="N",
        help="With --agentverify-live, skip the remaining live runs once the session's live runs have made N LLM calls (checked before each run).",
    )
    parser.addoption(
        "--agentverify-max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="With --agentverify-live, skip the remaining live runs once the session's live runs have used N tokens, input and output (checked before each run).",
    )
    parser.addoption(
        "--agentverify-prices",
        default=None,
        metavar="FILE",
        help="Prices (USD per 1M tokens, TOML) over LiteLLM's published table, which is used by default when LiteLLM is installed; 'none' for no prices. Overrides the agentverify_prices ini setting.",
    )
    parser.addini(
        "agentverify_prices",
        default="",
        help="Prices (USD per 1M tokens, a TOML file) over LiteLLM's published table, or 'none' for no prices.",
    )
    parser.addoption(
        "--agentverify-samples",
        default=None,
        metavar="DIR",
        help="With --agentverify-live, save each live run's cassettes under DIR/<test file>/<test name>/ as <cassette name>.sample-<run>.yaml.",
    )
    parser.addoption(
        "--agentverify-results",
        default=None,
        metavar="PATH",
        help="With --agentverify-live, write each run's and each assertion's outcome, and the pass rates, to PATH as JSON Lines.",
    )


def pytest_configure(config):  # type: ignore[no-untyped-def]
    """Register the agentverify marker and check the live-run options."""
    from agentverify.live import check_options
    from agentverify.stale import check_options as check_stale_options

    check_options(config)
    check_stale_options(config)
    from agentverify.pricing import load_prices, use_prices

    option, ini = config.getoption("--agentverify-prices", default=None), config.getini("agentverify_prices")
    setting = option if isinstance(option, str) and option else ini if isinstance(ini, str) and ini else None
    if setting is not None and setting.strip().lower() != "none" and setting is ini:
        from pathlib import Path

        root = getattr(config, "inipath", None)
        if root is not None and not Path(setting).is_absolute():  # a path in the settings is relative to the settings file
            setting = str(Path(root).parent / setting)
    use_prices(load_prices(setting), chosen=setting is not None)
    config.addinivalue_line(
        "markers",
        "agentverify(runs=None, min_pass_rate=1.0, collect=True, group=None, max_cost_p90=None, max_cost_per_pass=None, max_duration_p90_ms=None): an agentverify agent test; with --agentverify-live, run it runs times live and require min_pass_rate (collect=False: its assertions raise as usual instead of recording their outcome); group= puts tests of the same difficulty together for cost per task, and the limits fail it when its live runs go over",
    )


def pytest_collection_modifyitems(config, items):  # type: ignore[no-untyped-def]
    """Check the live-run settings of every marked test before any runs."""
    from agentverify.live import _collects, cost_settings, live_settings

    for item in items:
        if item.get_closest_marker("agentverify") is not None:
            cost_settings(item)  # a wrong group or limit fails in any session, not only a live one
        if live_settings(item) is not None:
            _collects(item)


@pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session):  # type: ignore[no-untyped-def]
    """Under --cassette-report, list the cassettes instead of running the tests."""
    if not session.config.getoption("--cassette-report", default=False):
        return None
    from agentverify.cassette.report import report

    report(session)
    return True


def pytest_sessionfinish(session):  # type: ignore[no-untyped-def]
    """Write the live-run results file (--agentverify-results), once, in the process that gathers every report."""
    from agentverify.cassette.recorder import _found_stale
    from agentverify.live import write_results

    write_results(session.config)
    _found_stale.clear()  # left by cassette(mode="record-stale") without the option, which does not run tests again


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item, nextitem):  # type: ignore[no-untyped-def]
    """Under --agentverify-live, run a test marked with runs= repeatedly and judge it by its pass rate."""
    from agentverify.live import run_protocol

    handled = run_protocol(item, nextitem)
    if handled is None and item.config.getoption("--cassette-mode", default=None) == "record-stale" and "cassette" in getattr(item, "fixturenames", ()):
        from agentverify.stale import record_stale_protocol

        return record_stale_protocol(item, nextitem)
    return handled


def pytest_runtest_logreport(report):  # type: ignore[no-untyped-def]
    from agentverify.cassette.recorder import _new_cassettes, _rerecorded, _stale_cassettes
    from agentverify.fixtures import NEW_PROPERTY, REREC_PROPERTY, STALE_PROPERTY
    from agentverify.live import collect

    collect(report)
    if report.when == "teardown":
        for name, value in report.user_properties:
            if name == STALE_PROPERTY:
                _stale_cassettes.extend(tuple(entry) for entry in value)
            elif name == NEW_PROPERTY:
                _new_cassettes.extend(tuple(entry) for entry in value)
            elif name == REREC_PROPERTY:
                _rerecorded.extend((path, test, list(places)) for path, test, places in value)


def _new_summary(terminalreporter, new):  # type: ignore[no-untyped-def]
    """The cassettes record-missing recorded in this run, to review and commit."""
    from agentverify.cassette.report import _relative

    if not new:
        return
    terminalreporter.section("agentverify: new cassettes")
    root = terminalreporter.config.rootpath
    for path in dict.fromkeys(path for path, _ in new):
        terminalreporter.write_line(printable(_relative(Path(path), root)))
    new.clear()


def _rerecorded_summary(terminalreporter, rerecorded):  # type: ignore[no-untyped-def]
    """The cassettes record-stale recorded again, and where each changed, to review before committing."""
    from agentverify.cassette.drift import describe
    from agentverify.cassette.report import _relative

    if not rerecorded:
        return
    terminalreporter.section("agentverify: re-recorded cassettes")
    root = terminalreporter.config.rootpath
    for path, _, places in rerecorded:
        terminalreporter.write_line(printable(f"{_relative(Path(path), root)}: {describe(places, limit=10) if places else 'no changes'}"))
    rerecorded.clear()


def pytest_terminal_summary(terminalreporter):  # type: ignore[no-untyped-def]
    """List the cassettes that no longer match the requests the agent makes, with the command to re-record them, and the pass rates of live runs."""
    from agentverify.cassette.recorder import _new_cassettes, _stale_cassettes
    from agentverify.cassette.report import _relative
    from agentverify.live import summary

    from agentverify.cassette.recorder import _rerecorded

    summary(terminalreporter)
    _new_summary(terminalreporter, _new_cassettes)
    _rerecorded_summary(terminalreporter, _rerecorded)

    if not _stale_cassettes:
        return
    root = terminalreporter.config.rootpath
    stale: dict[str, tuple[set[str], set[str]]] = {}
    for path, test_id, field in _stale_cassettes:
        fields, tests = stale.setdefault(path, (set(), set()))
        fields.add(field)
        if test_id:
            tests.add(test_id)
    terminalreporter.section("agentverify: stale cassettes")
    for path, (fields, tests) in stale.items():
        shown = _relative(Path(path), root)
        verbatim = ("expired", "drift")
        changed = [f for f in sorted(fields) if not f.startswith(verbatim)]
        reasons = ([f"{', '.join(changed)} changed"] if changed else []) + [f for f in sorted(fields) if f.startswith(verbatim)]
        terminalreporter.write_line(printable(f"{shown}  ({'; '.join(reasons)})"))
    every_test = sorted(set().union(*(tests for _, tests in stale.values())))
    if every_test:
        import shlex

        terminalreporter.write_line("")
        terminalreporter.write_line(f"Re-record them with (from {root}):")
        terminalreporter.write_line(printable("  pytest --cassette-mode=record " + " ".join(shlex.quote(t) for t in every_test)))
    _stale_cassettes.clear()
