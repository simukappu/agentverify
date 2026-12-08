"""Tests for --cassette-mode=record-stale: record only the cassettes that are missing, expired, or no longer match."""

from __future__ import annotations

import pytest
import yaml

# Imported here so pytester's in-process runs, which drop modules first imported during a run, keep them.
import agentverify.cassette.tool_hooks  # noqa: F401
import agentverify.plugin  # noqa: F401
import agentverify.stale  # noqa: F401
from agentverify.cassette.recorder import CassetteMode, _resolve_provider

_resolve_provider("openai")

pytest_plugins = ["pytester"]

AGENT = """
import os
from agentverify import assert_final_output
from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
from agentverify.cassette.recorder import CassetteMode

CALLS = []

def agent(rec):
    request = NormalizedRequest(messages=[{"role": "user", "content": "Weather?"}], model="m", parameters={"system": os.environ.get("PROMPT", "Be brief.")})
    if rec.mode == CassetteMode.REPLAY:
        from agentverify.cassette.adapters.base import _replay_or_miss
        return _replay_or_miss(rec, rec._adapter, request, lambda response: response).content
    CALLS.append(1)
    if os.environ.get("BREAK"):
        raise RuntimeError("the model is down")
    rec.record(request, NormalizedResponse(content="Sunny"))
    return "Sunny"

def test_weather(cassette):
    with cassette("weather.yaml", drift=os.environ.get("DRIFT", "off")) as rec:
        answer = agent(rec)
    assert_final_output(rec.to_execution_result(), contains="Sunny")
    print("LIVE CALLS", len(CALLS))
"""


def _run(pytester, *args):
    return pytester.runpytest_inprocess("-p", "agentverify", "--cassette-mode=record-stale", "-s", *args)


@pytest.fixture
def project(pytester):
    pytester.makepyfile(test_weather=AGENT)
    return pytester


def test_missing_then_fresh(project, monkeypatch):
    result = _run(project)
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*LIVE CALLS 1*", "*agentverify: new cassettes*", "cassettes/weather.yaml"])
    result = _run(project)
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*LIVE CALLS 0*"])
    assert "re-recorded" not in result.stdout.str() and "stale cassettes" not in result.stdout.str()


def test_a_cassette_that_no_longer_matches_is_recorded_on_a_second_run(project, monkeypatch):
    _run(project)
    monkeypatch.setenv("PROMPT", "Be kind.")
    result = _run(project)
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*LIVE CALLS 1*", "*agentverify: re-recorded cassettes*", "cassettes/weather.yaml: request[0].system"])
    assert "stale cassettes" not in result.stdout.str()
    document = yaml.safe_load((project.path / "cassettes" / "weather.yaml").read_text())
    assert document["interactions"][0]["request"]["parameters"]["system"] == "Be kind."
    monkeypatch.setenv("PROMPT", "Be kind.")
    _run(project).stdout.fnmatch_lines(["*LIVE CALLS 0*"])


def test_drift_that_fails_counts_as_stale(project, monkeypatch):
    _run(project)
    path = project.path / "cassettes" / "weather.yaml"
    document = yaml.safe_load(path.read_text())
    document["interactions"][0]["request"]["parameters"]["temperature"] = 0.5
    path.write_text(yaml.safe_dump(document))
    monkeypatch.setenv("DRIFT", "fail")
    result = _run(project)
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*re-recorded cassettes*", "cassettes/weather.yaml: request[0].parameters.temperature"])


def test_an_expired_cassette_is_recorded_from_the_start(project):
    _run(project)
    path = project.path / "cassettes" / "weather.yaml"
    document = yaml.safe_load(path.read_text())
    document["metadata"]["recorded_at"] = "2020-01-01T00:00:00+00:00"
    path.write_text(yaml.safe_dump(document))
    result = _run(project, "--cassette-max-age=30d")
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*LIVE CALLS 1*", "cassettes/weather.yaml: no changes"])
    assert "2020" not in path.read_text()


def test_a_recording_that_fails_keeps_the_old_cassette(project, monkeypatch):
    _run(project)
    path = project.path / "cassettes" / "weather.yaml"
    before = path.read_text()
    monkeypatch.setenv("PROMPT", "Be kind.")
    monkeypatch.setenv("BREAK", "1")
    result = _run(project)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*RuntimeError: the model is down*"])
    assert path.read_text() == before and "re-recorded" not in result.stdout.str()


def test_a_failure_that_is_not_a_stale_cassette_is_not_run_again(pytester):
    pytester.makepyfile("""
CALLS = []

def test_fails(cassette):
    CALLS.append(1)
    assert len(CALLS) > 1
""")
    _run(pytester).assert_outcomes(failed=1)


def test_the_mode_on_the_recorder(tmp_path):
    from agentverify import LLMCassetteRecorder

    assert LLMCassetteRecorder(tmp_path / "none.yaml", mode=CassetteMode.RECORD_STALE).mode == CassetteMode.RECORD


def test_more_calls_than_recorded_count_as_stale(project, monkeypatch):
    _run(project)
    path = project.path / "cassettes" / "weather.yaml"
    document = yaml.safe_load(path.read_text())
    document["interactions"] = []  # the agent now makes a call the cassette does not have
    path.write_text(yaml.safe_dump(document))
    result = _run(project)
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*LIVE CALLS 1*", "cassettes/weather.yaml: interactions (count 0 → 1)"])


def test_a_tool_call_with_no_recording_counts_as_stale(pytester):
    pytester.makepyfile("""
import os
from agentverify import cassette_tool

@cassette_tool
def lookup(city):
    return {"city": city}

def test_tools(cassette):
    with cassette("tools.yaml") as rec:
        lookup(os.environ.get("CITY", "Tokyo"))
""")
    _run(pytester).assert_outcomes(passed=1)
    import os

    os.environ["CITY"] = "Paris"
    try:
        result = _run(pytester)
    finally:
        del os.environ["CITY"]
    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*agentverify: re-recorded cassettes*"])


def test_tests_without_a_cassette_are_left_to_pytest(pytester):
    pytester.makepyfile("def test_plain():\n    pass\n")
    result = _run(pytester, "-v")
    result.assert_outcomes(passed=1)


def test_an_unreadable_previous_recording_does_not_fail_the_test(tmp_path):
    from agentverify import LLMCassetteRecorder
    from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
    from agentverify.cassette.recorder import _rerecord, _rerecorded

    path = tmp_path / "w.yaml"
    path.write_text("interactions: []\n")
    _rerecord.add(str(path))
    try:
        rec = LLMCassetteRecorder(path, mode=CassetteMode.RECORD_STALE)
        rec._previous = "interactions: [{request: 5}]\n"  # a layout the reader rejects
        with rec:
            rec.record(NormalizedRequest(messages=[], model="m"), NormalizedResponse(content="a"))
    finally:
        _rerecord.discard(str(path))
    assert _rerecorded.pop() == (str(path), None, ["(the previous recording could not be read)"])


def test_reruns_are_warned_about(tmp_path):
    from agentverify.stale import RERUNS_WARNING, check_options

    class Config:
        def __init__(self, options):
            self.options, self.warnings = options, []

        def getoption(self, name, default=None):
            return self.options.get(name, default)

        def issue_config_time_warning(self, warning, stacklevel):
            self.warnings.append(str(warning))

    for options, warned in [({"--cassette-mode": "record-stale", "reruns": 2}, True), ({"--cassette-mode": "record-stale", "reruns": 0}, False), ({"--cassette-mode": "replay", "reruns": 2}, False)]:
        config = Config(options)
        check_options(config)
        assert config.warnings == ([RERUNS_WARNING] if warned else [])
