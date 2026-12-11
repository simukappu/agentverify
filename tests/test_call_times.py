"""When each tool call started: recorded in the cassette, on ToolCall.at, and as the time of its trace event."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from agentverify import ExecutionResult, Step, ToolCall, Trace, check_trajectory
from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder, _add_call_times
from agentverify.cassette.tools import ToolExecution
from agentverify.temporal import after, call

WEATHER = Path(__file__).parent / "compat" / "cassettes" / "v0_13_0-strands-weather-forecaster-weather_seattle.yaml"


def _replayed(path: Path) -> ExecutionResult:
    rec = LLMCassetteRecorder(path, mode=CassetteMode.REPLAY, provider="bedrock")
    for request, _ in list(rec._interactions):
        rec.lookup(request)
    return rec.to_execution_result()


def test_replay_gives_each_call_its_recorded_time(tmp_path):
    document = yaml.safe_load(WEATHER.read_text(encoding="utf-8"))
    document["tool_executions"][0]["at"] = "2026-12-11T10:00:00.000Z"
    document["tool_executions"][1]["at"] = "2026-12-11T10:00:02.500Z"
    path = tmp_path / "timed.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    result = _replayed(path)
    assert [c.at for c in result.tool_calls] == [datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc), datetime(2026, 12, 11, 10, 0, 2, 500000, tzinfo=timezone.utc)]
    events = [e for e in Trace.from_result(result) if e.kind == "tool_call"]
    assert [e.at for e in events] == [c.at for c in result.tool_calls]
    # Time rules now work on a cassette's run.
    assert check_trajectory(result, after(call("http_request"), call("http_request"), within=timedelta(seconds=1))) != []
    assert [v.position for v in check_trajectory(result, after(call("http_request"), call("http_request"), within=timedelta(seconds=3)))] == [1]  # the last call has none after it
    assert result.to_dict()["steps"][0]["tool_calls"][0]["at"] == "2026-12-11T10:00:00+00:00"
    assert ExecutionResult.from_dict(result.to_dict()).tool_calls[1].at == result.tool_calls[1].at


def test_a_cassette_without_times_has_none():
    assert [c.at for c in _replayed(WEATHER).tool_calls] == [None, None]
    assert all(e.at is None for e in Trace.from_result(_replayed(WEATHER)))


def test_record_keeps_the_start_time(tmp_path):
    from agentverify import cassette_tool

    @cassette_tool
    def ping() -> str:
        return "pong"

    with LLMCassetteRecorder(tmp_path / "t.yaml", mode=CassetteMode.RECORD) as rec:
        before = datetime.now(timezone.utc)
        ping()
    recorded = rec._tool_session.recorded[0].at
    moment = datetime.fromisoformat(recorded.replace("Z", "+00:00"))
    assert recorded.endswith("Z") and before - timedelta(seconds=1) <= moment <= datetime.now(timezone.utc)
    assert yaml.safe_load((tmp_path / "t.yaml").read_text())["tool_executions"][0]["at"] == recorded


def test_calls_take_times_in_order_by_name_and_arguments():
    result = ExecutionResult(steps=[Step(index=0, tool_calls=[ToolCall("a", {"x": 1}), ToolCall("a", {"x": 1}), ToolCall("b", {}), ToolCall("c", {})])])
    executions = [ToolExecution("b", {}, at="2026-12-11T10:00:03Z"), ToolExecution("a", {"x": 1}, at="2026-12-11T10:00:01Z"), ToolExecution("a", {"x": 1}), ToolExecution("a", {"x": 2}, at="2026-12-11T10:00:09Z")]
    _add_call_times(result, executions)
    assert [c.at.second if c.at else None for c in result.tool_calls] == [1, None, 3, None]
    assert ToolExecution.from_dict({"name": "a", "arguments": {}, "at": 5}).at is None  # only text is a time here


def test_sanitized_arguments_still_match_and_parallel_calls_keep_their_start_order():
    from agentverify.cassette.sanitize import sanitize_tool_arguments

    result = ExecutionResult(steps=[Step(index=0, tool_calls=[ToolCall("login", {"user": "a", "password": "x"}), ToolCall("fetch", {"x": 1}), ToolCall("fetch", {"x": 1})])])
    executions = [
        ToolExecution("login", sanitize_tool_arguments({"user": "a", "password": "x"}), at="2026-12-11T10:00:00Z"),
        ToolExecution("fetch", {"x": 1}, at="2026-12-11T10:00:05Z"),  # finished first, started second
        ToolExecution("fetch", {"x": 1}, at="2026-12-11T10:00:01Z"),
    ]
    _add_call_times(result, executions, sanitize_tool_arguments)
    assert [c.at.second for c in result.tool_calls] == [0, 1, 5]


def test_times_that_cannot_be_read_are_left_out():
    assert ToolExecution.from_dict({"name": "a", "arguments": {}, "at": "unknown"}).at is None
    assert ToolExecution.from_dict({"name": "a", "arguments": {}, "at": ""}).at is None
    assert ExecutionResult.from_dict({"steps": [{"tool_calls": [{"name": "a", "at": "soon"}]}]}).tool_calls[0].at is None
    assert ExecutionResult.from_dict({"tool_calls": [{"name": "a", "at": 0}]}).tool_calls[0].at == datetime(1970, 1, 1, tzinfo=timezone.utc)


def test_tool_call_at_reads_text_and_numbers():
    import pytest

    assert ToolCall("a", at="2026-12-11T10:00:00Z").at == datetime(2026, 12, 11, 10, tzinfo=timezone.utc)
    assert ToolCall("a", at=0).at == datetime(1970, 1, 1, tzinfo=timezone.utc)
    assert ToolCall("a", at=datetime(2026, 12, 11, 10)).at.tzinfo == timezone.utc
    assert ExecutionResult(steps=[Step(index=0, tool_calls=[ToolCall("a", at="2026-12-11T10:00:00Z")])]).to_dict()["steps"][0]["tool_calls"][0]["at"] == "2026-12-11T10:00:00+00:00"
    with pytest.raises(ValueError):
        ToolCall("a", at="soon")
