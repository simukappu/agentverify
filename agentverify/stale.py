"""``--cassette-mode=record-stale``: record only the cassettes that need it.

A cassette that does not exist, or is past its ``max_age``, is recorded from the start. The others replay; when a replay finds that a cassette no longer matches (a request mismatch, or drift with ``drift="fail"``), the test runs once more with those cassettes recorded, and only that run is reported. The first run calls no model, so only the stale cassettes cost anything.
"""

from __future__ import annotations

from typing import Any

import pytest

RERUNS_WARNING = (
    "--cassette-mode=record-stale runs the tests that use the cassette fixture itself (to record a stale cassette, it runs the test again), "
    "so --reruns does not apply to them; tests without a cassette are rerun as usual"
)


def check_options(config: Any) -> None:
    """Warn once when record-stale is combined with pytest-rerunfailures' --reruns, which it overrides for cassette tests."""
    if config.getoption("--cassette-mode", default=None) == "record-stale" and config.getoption("reruns", default=None):
        config.issue_config_time_warning(pytest.PytestConfigWarning(RERUNS_WARNING), stacklevel=2)


def record_stale_protocol(item: Any, nextitem: Any) -> bool:
    """Run *item*; if a replay found stale cassettes and the run failed, run it again recording them. Log the reported run; True."""
    from _pytest.runner import runtestprotocol

    from agentverify.cassette.recorder import _found_stale, _rerecord
    from agentverify.fixtures import STALE_PROPERTY

    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    reports = runtestprotocol(item, nextitem=nextitem, log=False)
    stale = {path for test, path in _found_stale if test == item.nodeid}
    _found_stale[:] = [entry for entry in _found_stale if entry[0] != item.nodeid]
    if stale and any(report.failed for report in reports):
        _rerecord.update(stale)
        # The first run's stale entries are about recordings this run replaces.
        item.user_properties[:] = [(name, value) for name, value in item.user_properties if name != STALE_PROPERTY]
        item._initrequest()
        try:
            reports = runtestprotocol(item, nextitem=nextitem, log=False)
        finally:
            _rerecord.difference_update(stale)
    for report in reports:
        item.ihook.pytest_runtest_logreport(report=report)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True
