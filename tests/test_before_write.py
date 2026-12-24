"""before_write: a check every cassette goes through before it is written, and the tool_times a replay_tools=False recording keeps."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from agentverify import cassette_tool, mutate_cassette
from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder
from agentverify.cassette.tools import ToolExecution
from agentverify.faults import set_field
from agentverify import ToolResultMutation

pytest_plugins = ["pytester"]

CALLS: list[str] = []


@cassette_tool
def lookup(name: str) -> dict:
    CALLS.append(name)
    return {"name": name, "status": "known"}


class Blocked(Exception):
    pass


def _refuse_names(document: dict) -> None:
    if "Alice" in yaml.safe_dump(document):
        raise Blocked("the cassette holds a family member's name")


def test_a_check_that_raises_stops_the_write_and_keeps_the_old_recording(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("old\n", encoding="utf-8")
    with pytest.raises(Blocked):
        with LLMCassetteRecorder(path, mode=CassetteMode.RECORD, before_write=_refuse_names):
            lookup("Alice")
    assert path.read_text(encoding="utf-8") == "old\n"
    assert list(tmp_path.iterdir()) == [path]  # no temporary file left


def test_a_check_that_passes_sees_the_document_and_cannot_change_it(tmp_path):
    seen: list[dict] = []

    def check(document: dict) -> None:
        seen.append(document)
        document["metadata"]["changed"] = True

    path = tmp_path / "c.yaml"
    with LLMCassetteRecorder(path, mode=CassetteMode.RECORD, before_write=check):
        lookup("Bob")
    written = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert seen[0]["tool_executions"][0]["arguments"] == {"name": "Bob"}
    assert "changed" not in written["metadata"]
    with pytest.raises(TypeError):
        LLMCassetteRecorder(path, before_write="pkg:check")


def test_mutate_cassette_checks_its_output_too(tmp_path):
    src = tmp_path / "src.yaml"
    with LLMCassetteRecorder(src, mode=CassetteMode.RECORD):
        lookup("Bob")
    rule = [ToolResultMutation("rename", "lookup", set_field("name", "Alice"))]
    with pytest.raises(Blocked):
        mutate_cassette(src, tmp_path / "dst.yaml", rule, before_write=_refuse_names)
    assert not (tmp_path / "dst.yaml").exists() and not (tmp_path / "dst.manifest.json").exists()
    mutate_cassette(src, tmp_path / "ok.yaml", [ToolResultMutation("rename", "lookup", set_field("name", "Carol"))], before_write=_refuse_names)
    assert (tmp_path / "ok.yaml").exists()


def test_the_fixture_takes_the_check_from_the_setting(pytester):
    pytester.makepyfile(checks='''
def refuse(document):
    raise RuntimeError("blocked by the setting")
''')
    pytester.makeini("[pytest]\nagentverify_before_write = checks:refuse\n")
    pytester.makepyfile(test_it='''
import pytest
from agentverify import cassette_tool

@cassette_tool
def ping():
    return "pong"

def test_record(cassette):
    with cassette("c.yaml", mode="record"):
        ping()

def test_explicit_wins(cassette):
    with cassette("d.yaml", mode="record", before_write=lambda d: None):
        ping()
''')
    pytester.syspathinsert()
    result = pytester.runpytest("-p", "no:cacheprovider")
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*blocked by the setting*"])
    assert not (pytester.path / "cassettes" / "c.yaml").exists() and (pytester.path / "cassettes" / "d.yaml").exists()


def test_a_bad_setting_is_an_error():
    from agentverify.fixtures import _function

    with pytest.raises(ValueError):
        _function("no_colon")
    assert _function(None) is None


def test_replay_tools_false_keeps_only_the_times(tmp_path):
    path = tmp_path / "t.yaml"
    CALLS.clear()
    with LLMCassetteRecorder(path, mode=CassetteMode.RECORD, replay_tools=False):
        lookup("Alice")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "tool_executions" not in document
    [entry] = document["tool_times"]
    assert set(entry) == {"name", "at", "elapsed_ms"} and entry["name"] == "lookup"  # no arguments or results
    # Replay still runs the tool for real: tool_times are only times.
    with LLMCassetteRecorder(path, mode=CassetteMode.REPLAY, replay_tools=False):
        assert lookup("Alice")["status"] == "known"
    assert CALLS == ["Alice", "Alice"]


def test_tool_times_give_calls_their_times_by_name(tmp_path):
    from agentverify import ExecutionResult, Step, ToolCall
    from agentverify.cassette.recorder import _add_call_times

    result = ExecutionResult(steps=[Step(index=0, tool_calls=[ToolCall("a", {"x": 1}), ToolCall("b", {}), ToolCall("a", {"x": 2})])])
    times = [ToolExecution("a", None, at="2026-12-12T10:00:00Z"), ToolExecution("a", None, at="2026-12-12T10:00:02Z"), ToolExecution("b", None, at="2026-12-12T10:00:01Z")]
    _add_call_times(result, times, by_name=True)
    assert [c.at.second for c in result.tool_calls] == [0, 1, 2]


def test_replay_reads_tool_times_into_tool_call_at(tmp_path):
    weather = Path(__file__).parent / "compat" / "cassettes" / "v0_14_0-strands-weather-forecaster-weather_seattle.yaml"
    document = yaml.safe_load(weather.read_text(encoding="utf-8"))
    executions = document.pop("tool_executions")
    document["tool_times"] = [{"name": e["name"], "step": e.get("step"), "at": e["at"]} for e in executions]
    path = tmp_path / "times.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    rec = LLMCassetteRecorder(path, mode=CassetteMode.REPLAY, provider="bedrock", replay_tools=False)
    for request, _ in list(rec._interactions):
        rec.lookup(request)
    times = [c.at for c in rec.to_execution_result().tool_calls]
    assert times == [datetime.fromisoformat(e["at"].replace("Z", "+00:00")) for e in executions]
    assert all(t is not None and t.tzinfo == timezone.utc for t in times)



def test_the_test_s_own_failure_wins_over_a_blocked_write(tmp_path):
    path = tmp_path / "c.yaml"
    with pytest.raises(AssertionError, match="the test failed"):
        with LLMCassetteRecorder(path, mode=CassetteMode.RECORD, before_write=_refuse_names):
            lookup("Alice")
            raise AssertionError("the test failed")
    assert not path.exists()


def test_a_pending_replay_error_comes_before_the_blocked_write(tmp_path):
    from agentverify import CassetteToolMismatchError

    path = tmp_path / "c.yaml"
    rec = LLMCassetteRecorder(path, mode=CassetteMode.RECORD, before_write=_refuse_names)
    with pytest.raises(CassetteToolMismatchError) as error:
        with rec:
            lookup("Alice")
            rec._tool_session.errors.append(CassetteToolMismatchError("x", {}, []))
    assert isinstance(error.value.__cause__, Blocked)


def test_the_fixture_can_turn_the_setting_off_and_a_bad_setting_says_so(pytester):
    pytester.makeini("[pytest]\nagentverify_before_write = no_such_module : check\n")
    pytester.makepyfile(test_it='''
from agentverify import cassette_tool

@cassette_tool
def ping():
    return "pong"

def test_off(cassette):
    with cassette("off.yaml", mode="record", before_write=None):
        ping()

def test_replay_never_imports_it(cassette, tmp_path):
    with cassette("missing.yaml", mode="auto"):
        pass

def test_bad(cassette):
    with cassette("bad.yaml", mode="record"):
        ping()
''')
    result = pytester.runpytest("-p", "no:cacheprovider")
    result.assert_outcomes(passed=2, failed=1)
    result.stdout.fnmatch_lines(["*agentverify_before_write = 'no_such_module : check'*"])


def test_mutate_cassette_checks_the_function_first(tmp_path):
    with pytest.raises(TypeError):
        mutate_cassette(tmp_path / "missing.yaml", tmp_path / "d.yaml", [], before_write="pkg:check")


def test_calibrate_judge_checks_the_judge_cassettes(tmp_path):
    from agentverify import ExecutionResult, JudgePair, calibrate_judge

    pair = JudgePair(original=ExecutionResult(final_output="Alice is home"), mutated=ExecutionResult(final_output="Alice is out"), kind="k")
    with pytest.raises(Blocked):
        calibrate_judge([pair], lambda subject: lookup("Alice") is None, judge_cassettes=tmp_path, before_write=_refuse_names)
    assert list(tmp_path.glob("*.yaml")) == []


def test_times_only_never_touches_results(tmp_path):
    from agentverify.cassette.tools import call_tool

    class Unsaveable:
        def __deepcopy__(self, memo):
            raise TypeError("cannot copy")

    def encode(result):
        raise AssertionError("a times-only recording must not encode results")

    with LLMCassetteRecorder(tmp_path / "t.yaml", mode=CassetteMode.RECORD, replay_tools=False):
        value = call_tool("client", {"x": 1}, lambda: Unsaveable(), encode=encode)
        with pytest.raises(ValueError):
            call_tool("fails", {}, lambda: (_ for _ in ()).throw(ValueError("boom")))
    assert isinstance(value, Unsaveable)
    assert [e["name"] for e in yaml.safe_load((tmp_path / "t.yaml").read_text())["tool_times"]] == ["client", "fails"]


def test_tool_times_match_on_the_step_too():
    from agentverify import ExecutionResult, Step, ToolCall
    from agentverify.cassette.recorder import _add_call_times

    result = ExecutionResult(steps=[Step(index=0), Step(index=1), Step(index=2, tool_calls=[ToolCall("lookup", {})])])
    times = [ToolExecution("lookup", None, step=0, at="2026-12-12T10:00:00Z"), ToolExecution("lookup", None, step=2, at="2026-12-12T10:05:00Z")]
    _add_call_times(result, times, by_name=True)
    assert result.tool_calls[0].at.minute == 5  # the call after step 2 takes step 2's time, not the first one recorded
    lone = ExecutionResult(steps=[Step(index=1, tool_calls=[ToolCall("lookup", {})])])
    _add_call_times(lone, times, by_name=True)
    assert lone.tool_calls[0].at is None  # no counterpart: no time, rather than another call's


def test_record_mode_gives_times_to_calls_with_credential_arguments(tmp_path):
    from agentverify import ExecutionResult, Step, ToolCall
    from agentverify.cassette.recorder import _add_call_times

    result = ExecutionResult(steps=[Step(index=0, tool_calls=[ToolCall("login", {"api_key": "sk-abc", "q": "x"})])])
    _add_call_times(result, [ToolExecution("login", {"api_key": "sk-abc", "q": "x"}, at="2026-12-12T10:00:00Z")])
    assert result.tool_calls[0].at is not None


def test_times_only_async_calls(tmp_path):
    import asyncio

    from agentverify.cassette.tools import acall_tool

    async def ok():
        return object()

    async def bad():
        raise ValueError("boom")

    async def run():
        await acall_tool("ok", {}, ok, encode=lambda r: (_ for _ in ()).throw(AssertionError("no encoding")))
        with pytest.raises(ValueError):
            await acall_tool("bad", {}, bad)

    with LLMCassetteRecorder(tmp_path / "a.yaml", mode=CassetteMode.RECORD, replay_tools=False):
        asyncio.run(run())
    assert [e["name"] for e in yaml.safe_load((tmp_path / "a.yaml").read_text())["tool_times"]] == ["ok", "bad"]


def test_the_setting_is_imported_once(pytester):
    pytester.makepyfile(checks2='''
CALLS = []
def count(document):
    CALLS.append(1)
''')
    pytester.makeini("[pytest]\nagentverify_before_write = checks2:count\n")
    pytester.makepyfile(test_two='''
import checks2
from agentverify import cassette_tool

@cassette_tool
def ping():
    return "pong"

def test_two_writes(cassette):
    with cassette("a.yaml", mode="record"):
        ping()
    with cassette("b.yaml", mode="record"):
        ping()
    assert len(checks2.CALLS) == 2
''')
    pytester.syspathinsert()
    pytester.runpytest("-p", "no:cacheprovider").assert_outcomes(passed=1)


def test_a_missing_cassette_in_auto_mode_warns(pytester):
    """AUTO with no cassette file calls the real API and saves nothing: the fixture says so, since it can spend provider credits."""
    pytester.makepyfile("""
def test_x(cassette):
    with cassette("none.yaml", provider="openai"):
        pass

def test_y(cassette):
    with cassette("none.yaml", provider="openai", mode="replay") as rec:
        pass
""")
    result = pytester.runpytest_inprocess("-p", "agentverify", "-k", "test_x")
    result.assert_outcomes(passed=1)
    assert "its calls go to the real API, which may spend provider credits" in result.stdout.str()
    # With the file there (replay), or in replay mode, no such warning.
    result = pytester.runpytest_inprocess("-p", "agentverify", "-k", "test_y")
    assert "its calls go to the real API" not in result.stdout.str()
