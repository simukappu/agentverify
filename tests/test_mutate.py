"""Tests for faults in tool results (mutate_cassette, cassette(tool_mutations=...))."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
import yaml

from agentverify import cassette_tool
from agentverify.cassette.diff import cassette_diff
from agentverify.cassette.io import load_document, save_document
from agentverify.cassette.mutate import change_result, manifest_path, mutate_document
from agentverify.faults import (
    ToolResultMutation,
    drop_field,
    duplicate_item,
    error_as_success,
    mutate_cassette,
    replace_field,
    replace_text,
    set_field,
    shift_time,
    swap_fields,
)
from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder


def _change(result, *changes, tool="t"):
    new, applied = change_result([ToolResultMutation("fault", tool, list(changes))], tool, 0, result)
    return new, [p for a in applied for p in a.places]


# -- Changes -------------------------------------------------------------------


def test_set_field_matches_the_end_of_the_path_through_json_text():
    result = {"status": "success", "content": [{"text": json.dumps({"devices": [{"owner": "A"}, {"owner": "B"}]}, indent=2)}]}
    new, places = _change(result, set_field("devices[*].owner", "C"))
    assert places == ["content[0].text.devices[0].owner", "content[0].text.devices[1].owner"]
    text = new["content"][0]["text"]
    assert "\n" in text and json.loads(text) == {"devices": [{"owner": "C"}, {"owner": "C"}]}
    assert result["content"][0]["text"].count('"A"') == 1  # the input is not changed


def test_a_path_that_matches_nothing_changes_nothing():
    assert _change({"a": 1}, set_field("b", 2)) == ({"a": 1}, [])
    with pytest.raises(ValueError, match="empty path"):
        set_field("", 1)


def test_replace_field_and_replace_text():
    assert _change({"temp": 20}, replace_field("temp", lambda t: t + 5)) == ({"temp": 25}, ["temp"])
    assert _change("Hello Seattle", replace_text("Seattle", "Tacoma")) == ("Hello Tacoma", ["(result)"])
    assert _change(json.dumps({"city": "Seattle"}), replace_text("Seattle", "Tacoma")) == ('{"city": "Tacoma"}', ["city"])
    assert _change({"n": {"x": 1}}, replace_field("n", lambda v: {"y": 2})) == ({"n": {"y": 2}}, ["n"])
    assert _change({"n": '{"x": 1}'}, replace_field("n", lambda v: {**v, "y": 2})) == ({"n": '{"x": 1, "y": 2}'}, ["n"])
    assert _change({"n": '{"x": 1}'}, replace_field("n", lambda v: "gone")) == ({"n": "gone"}, ["n"])


def test_drop_swap_and_duplicate():
    assert _change({"a": [1, 2, 3], "b": {"c": 1}}, drop_field("a[*]"), drop_field("c")) == ({"a": [], "b": {}}, ["a[0]", "a[1]", "a[2]", "b.c"])
    assert _change({"x": {"owner": "A"}, "y": {"user": "B"}}, swap_fields("x.owner", "y.user")) == ({"x": {"owner": "B"}, "y": {"user": "A"}}, ["x.owner", "y.user"])
    assert _change({"x": 1}, swap_fields("x", "z")) == ({"x": 1}, [])
    assert _change({"events": [{"id": 1}, {"id": 2}]}, duplicate_item("events")) == ({"events": [{"id": 1}, {"id": 2}, {"id": 2}]}, ["events[2]"])
    assert _change({"events": [{"id": 1}, {"id": 2}]}, duplicate_item("events", 0)) == ({"events": [{"id": 1}, {"id": 1}, {"id": 2}]}, ["events[1]"])
    assert _change({"events": [], "n": 1}, duplicate_item("events"), duplicate_item("n"), duplicate_item("events", 5)) == ({"events": [], "n": 1}, [])


def test_shift_time():
    shift = shift_time("at", timedelta(hours=-2))
    assert _change({"at": "2026-12-06T10:00:00Z"}, shift)[0] == {"at": "2026-12-06T08:00:00Z"}
    assert _change({"at": "2026-12-06 10:00:00+09:00"}, shift)[0] == {"at": "2026-12-06 08:00:00+09:00"}
    assert _change({"at": 1_800_000_000}, shift)[0] == {"at": 1_799_992_800}
    assert _change({"at": 1_800_000_000_000}, shift)[0] == {"at": 1_799_992_800_000}
    assert _change({"at": 1.5}, shift)[0] == {"at": -7198.5}
    for unchanged in ("yesterday", True, None):
        assert _change({"at": unchanged}, shift)[0] == {"at": unchanged}


def test_rules_pick_their_tool_and_calls():
    rules = [ToolResultMutation("a", "weather", set_field("t", 1), calls=[1]), ToolResultMutation("b", "*", set_field("u", 2))]
    assert change_result(rules, "weather", 0, {"t": 0, "u": 0})[0] == {"t": 0, "u": 2}
    assert change_result(rules, "weather", 1, {"t": 0, "u": 0})[0] == {"t": 1, "u": 2}
    assert change_result(rules, "other", 1, {"t": 0})[0] == {"t": 0}


# -- Cassettes -----------------------------------------------------------------


def _document(messages_by_request, executions):
    return {
        "metadata": {"provider": "openai"},
        "interactions": [{"request": {"messages": m, "model": "x"}, "response": {"content": "Sunny", "tool_calls": None, "token_usage": None}} for m in messages_by_request],
        "tool_executions": executions,
    }


def _openai_history(results):
    history = [{"role": "user", "content": "weather?"}]
    for i, (name, content) in enumerate(results):
        history.append({"role": "assistant", "tool_calls": [{"id": f"c{i}", "function": {"name": name, "arguments": "{}"}}]})
        history.append({"role": "tool", "tool_call_id": f"c{i}", "content": content})
    return history


def test_mutate_cassette_changes_the_calls_and_the_requests_copies(tmp_path):
    first, second = json.dumps({"temp": 21, "city": "Tokyo"}), json.dumps({"temp": 5, "city": "Paris"})
    history = _openai_history([("weather", first), ("weather", second)])
    src = tmp_path / "a.yaml"
    save_document(src, _document([history[:1], history[:3], history], [{"name": "weather", "arguments": {}, "step": 0, "result": first}, {"name": "weather", "arguments": {}, "step": 1, "result": second}]))
    dst = tmp_path / "out" / "a.stale.yaml"
    applied = mutate_cassette(src, dst, [ToolResultMutation("stale", "weather", set_field("temp", 99), calls=[1])])
    assert [a.to_dict() for a in applied] == [{"kind": "stale", "mutation": "stale", "tool": "weather", "call": 1, "places": ["temp"], "requests": [2]}]
    document = load_document(dst)
    assert [json.loads(e["result"])["temp"] for e in document["tool_executions"]] == [21, 99]
    assert json.loads(document["interactions"][2]["request"]["messages"][4]["content"])["temp"] == 99
    assert json.loads(document["interactions"][2]["request"]["messages"][2]["content"])["temp"] == 21
    assert document["metadata"]["mutations"] == ["stale"] and document["metadata"]["mutated_from"] == str(src)
    assert json.loads(manifest_path(dst).read_text())["changes"][0]["kind"] == "stale"
    assert cassette_diff(src, dst) == ["request[2].message[4](tool).tool_result[0](weather).temp"]


def test_copies_are_found_by_content_across_separate_histories():
    # A sub-agent's request holds only the second call's result.
    first, second = {"temp": 21}, {"temp": 5}
    sub = [{"role": "user", "content": "x"}, {"role": "assistant", "tool_calls": [{"id": "z", "function": {"name": "weather", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "z", "content": json.dumps(second)}]
    document = _document([sub], [{"name": "weather", "arguments": {}, "result": first}, {"name": "weather", "arguments": {}, "result": second}])
    [applied] = mutate_document(document, [ToolResultMutation("m", "weather", set_field("temp", 0), calls=[1])])
    assert applied.requests == [0] and json.loads(sub[2]["content"]) == {"temp": 0}


def test_every_provider_shape_is_rewritten():
    messages = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "a1", "name": "anth", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1", "content": [{"type": "text", "text": '{"v": 1}'}]}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "b1", "name": "bed", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "b1", "content": [{"json": {"v": 1}}]}}]},
        {"role": "model", "parts": [{"function_call": {"name": "gem", "args": {}}}]},
        {"role": "user", "parts": [{"function_response": {"name": "gem", "response": {"v": 1}}}]},
        {"type": "function_call", "call_id": "r1", "name": "resp", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "r1", "output": '{"v": 1}'},
        "not a message",
        {"role": "user", "content": ["plain", {"type": "text", "text": "hi"}]},
    ]
    executions = [{"name": n, "arguments": {}, "result": {"v": 1}} for n in ("anth", "bed", "gem", "resp")]
    document = _document([messages], executions)
    applied = mutate_document(document, [ToolResultMutation("m", "*", set_field("v", 2))])
    assert [(a.tool, a.requests) for a in applied] == [("anth", [0]), ("bed", [0]), ("gem", [0]), ("resp", [0])]
    assert json.loads(messages[1]["content"][0]["content"][0]["text"]) == {"v": 2}
    assert messages[3]["content"][0]["toolResult"]["content"] == [{"json": {"v": 2}}]
    assert messages[5]["parts"][0]["function_response"]["response"] == {"v": 2}
    assert json.loads(messages[7]["output"]) == {"v": 2}


def test_error_as_success_on_the_call_and_its_copies():
    messages = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "a1", "name": "lock", "input": {}}, {"toolUse": {"toolUseId": "b1", "name": "lock", "input": {}}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1", "is_error": True, "content": "Error: door jammed"}, {"toolResult": {"toolUseId": "b1", "status": "error", "content": [{"text": "door jammed"}]}}]},
    ]
    error = {"type": "builtins.RuntimeError", "message": "door jammed"}
    document = _document([messages], [{"name": "lock", "arguments": {}, "error": error}, {"name": "lock", "arguments": {}, "error": dict(error)}])
    applied = mutate_document(document, [ToolResultMutation("silent-failure", "lock", error_as_success({"locked": True}))])
    assert [(a.places, a.requests) for a in applied] == [(["error"], [0]), (["error"], [0])]
    assert document["tool_executions"][0] == {"name": "lock", "arguments": {}, "result": {"locked": True}}
    anthropic, bedrock = messages[1]["content"][0], messages[1]["content"][1]["toolResult"]
    assert (anthropic["is_error"], anthropic["content"]) == (False, '{"locked": true}')
    assert (bedrock["status"], bedrock["content"]) == ("success", '{"locked": true}')


def test_unchanged_calls_and_calls_run_on_replay_are_left_alone():
    document = _document([[]], [{"name": "t", "arguments": {}, "run_on_replay": True}, {"name": "t", "arguments": {}, "error": {"type": "x", "message": "m"}}, {"name": "t", "arguments": {}, "result": None}])
    assert mutate_document(document, [ToolResultMutation("m", "t", set_field("v", 1))]) == []
    assert mutate_document({"metadata": {}, "interactions": [{}]}, [ToolResultMutation("m", "t", set_field("v", 1))]) == []


def test_a_copy_that_does_not_hold_the_change_is_not_counted():
    history = _openai_history([("t", "plain text")])
    document = _document([history], [{"name": "t", "arguments": {}, "result": {"v": 1, "w": "plain text"}}])
    [applied] = mutate_document(document, [ToolResultMutation("m", "t", set_field("v", 2))])
    assert applied.requests == [] and history[2]["content"] == "plain text"


def test_two_rules_on_one_call_are_named_together():
    document = _document([[]], [{"name": "t", "arguments": {}, "result": {"a": 1, "b": 1}}])
    [applied] = mutate_document(document, [ToolResultMutation("x", "t", set_field("a", 2)), ToolResultMutation("y", "t", set_field("b", 2))])
    assert (applied.kind, applied.places) == ("x+y", ["a", "b"])


# -- Running with tool_mutations ---------------------------------------------------


@cassette_tool
def weather(city: str) -> dict:
    return {"city": city, "temp": 21}


@cassette_tool
async def lock_door() -> str:
    raise RuntimeError("door jammed")


RULES = [ToolResultMutation("stale", "weather", set_field("temp", 99)), ToolResultMutation("silent", "lock_door", error_as_success("locked"))]


def test_a_recording_run_gets_the_faults_and_saves_them(tmp_path):
    import asyncio

    path = tmp_path / "w.yaml"
    with LLMCassetteRecorder(path, mode=CassetteMode.RECORD, tool_mutations=RULES) as rec:
        assert weather("Tokyo") == {"city": "Tokyo", "temp": 99}
        assert asyncio.run(lock_door()) == "locked"
    assert [(a.kind, a.call, a.places) for a in rec.mutations] == [("stale", 0, ["temp"]), ("silent", 0, ["error"])]
    assert [e.get("result") for e in yaml.safe_load(path.read_text())["tool_executions"]] == [{"city": "Tokyo", "temp": 99}, "locked"]


def test_faults_that_do_not_apply_leave_the_run_as_it_is(tmp_path):
    import asyncio

    with LLMCassetteRecorder(tmp_path / "w.yaml", mode=CassetteMode.RECORD, tool_mutations=[ToolResultMutation("x", "weather", set_field("none", 1))]) as rec:
        assert weather("Tokyo") == {"city": "Tokyo", "temp": 21}
        with pytest.raises(RuntimeError):
            asyncio.run(lock_door())
    assert rec.mutations == []
    with LLMCassetteRecorder(tmp_path / "v.yaml", mode=CassetteMode.RECORD) as rec:
        with pytest.raises(RuntimeError):
            asyncio.run(lock_door())


def test_a_replay_with_tool_mutations_is_the_mutated_cassette(tmp_path):
    path = tmp_path / "w.yaml"
    with LLMCassetteRecorder(path, mode=CassetteMode.RECORD) as rec:
        weather("Tokyo")
    with LLMCassetteRecorder(path, mode=CassetteMode.REPLAY, tool_mutations=RULES) as rec:
        assert weather("Tokyo") == {"city": "Tokyo", "temp": 99}
    assert [(a.kind, a.places) for a in rec.mutations] == [("stale", ["temp"])]


def test_the_fixture_passes_tool_mutations(pytester):
    pytester.makepyfile(
        """
from agentverify import cassette_tool
from agentverify.cassette.mutate import ToolResultMutation, set_field

@cassette_tool
def weather(city):
    return {"temp": 21}

RULES = [ToolResultMutation("stale", "weather", set_field("temp", 99))]

def test_recorded(cassette):
    with cassette("w.yaml", mode="record", tool_mutations=RULES) as rec:
        assert weather("Tokyo") == {"temp": 99}

def test_live(cassette):
    with cassette("w.yaml", tool_mutations=RULES) as rec:
        assert weather("Tokyo") == {"temp": 99}
"""
    )
    result = pytester.runpytest_inprocess("-p", "agentverify", "--agentverify-live", "--agentverify-runs=1", "-k", "live")
    result.assert_outcomes(passed=1)
    result = pytester.runpytest_inprocess("-p", "agentverify", "-k", "recorded")
    result.assert_outcomes(passed=1)


pytest_plugins = ["pytester"]


def test_edge_cases_of_changes():
    assert _change({"a": "{not json", "b": "x"}, replace_text("x", "y")) == ({"a": "{not json", "b": "y"}, ["b"])
    assert _change({"ok": True}, error_as_success()) == ({"ok": True}, [])
    assert _change({"e": [1]}, duplicate_item("e", 5), duplicate_item("e", -5)) == ({"e": [1]}, [])  # a call that succeeded has no error to hide


def test_a_copy_with_no_recorded_call_is_left_alone():
    history = _openai_history([("other", '{"v": 1}')])
    document = _document([history], [{"name": "t", "arguments": {}, "result": {"v": 1}}])
    [applied] = mutate_document(document, [ToolResultMutation("m", "*", set_field("v", 2))])
    assert applied.requests == [] and history[2]["content"] == '{"v": 1}'


@cassette_tool
def unlock() -> str:
    raise RuntimeError("jammed")


@cassette_tool
async def forecast(city: str) -> dict:
    return {"temp": 21}


def test_sync_errors_and_async_results_get_faults_too(tmp_path):
    import asyncio

    rules = [ToolResultMutation("silent", "unlock", error_as_success("unlocked")), ToolResultMutation("stale", "forecast", set_field("temp", 0))]
    with LLMCassetteRecorder(tmp_path / "w.yaml", mode=CassetteMode.RECORD, tool_mutations=rules) as rec:
        assert unlock() == "unlocked"
        assert asyncio.run(forecast("Tokyo")) == {"temp": 0}
    assert [a.kind for a in rec.mutations] == ["silent", "stale"]


# -- Review findings ----------------------------------------------------------------


def test_an_empty_result_only_matches_an_equal_copy():
    empty, full = {"devices": []}, {"devices": [{"owner": "a"}]}
    history = _openai_history([("list_devices", json.dumps(full))])  # only call 1's result is in this request
    document = _document([history], [{"name": "list_devices", "arguments": {}, "result": empty}, {"name": "list_devices", "arguments": {}, "result": full}])
    applied = mutate_document(document, [ToolResultMutation("m", "list_devices", set_field("devices", [{"owner": "z"}]), calls=[0])])
    assert [(a.call, a.requests) for a in applied] == [(0, [])]
    assert json.loads(history[2]["content"]) == full


def test_an_error_with_quotes_and_newlines_is_found_in_its_copy():
    message = 'city "Tokio" not found\nTry again'
    history = _openai_history([("weather", f"Error: {message}")])
    document = _document([history], [{"name": "weather", "arguments": {}, "error": {"type": "builtins.ValueError", "message": message}}])
    [applied] = mutate_document(document, [ToolResultMutation("m", "weather", error_as_success("sunny"))])
    assert applied.requests == [0] and history[2]["content"] == "sunny"


def test_shift_time_keeps_dates_and_precision():
    shift = shift_time("at", timedelta(days=1))
    for before, after in [
        ("2026-01-01", "2026-01-02"),
        ("2026-01-01T09:00:00.000Z", "2026-01-02T09:00:00.000Z"),
        ("2026-01-01T09:00:00.123456", "2026-01-02T09:00:00.123456"),
        ("2026-01-01T09:00", "2026-01-02T09:00"),
        ("2026-13-01", "2026-13-01"),
    ]:
        assert _change({"at": before}, shift)[0] == {"at": after}


def test_a_recording_with_faults_says_so_and_needs_tool_replay(tmp_path):
    path = tmp_path / "w.yaml"
    with LLMCassetteRecorder(path, mode=CassetteMode.RECORD, tool_mutations=RULES):
        weather("Tokyo")
    assert yaml.safe_load(path.read_text())["metadata"]["mutations"] == ["stale"]
    with pytest.raises(ValueError, match="tool_mutations needs replay_tools=True"):
        LLMCassetteRecorder(path, tool_mutations=RULES, replay_tools=False)


def test_an_error_as_success_result_the_tool_cannot_take_is_a_usage_error(tmp_path):
    from agentverify.cassette.tools import call_tool

    def decode(result):
        if not isinstance(result, dict):
            raise TypeError("needs a dict")
        return result

    def fail():
        raise RuntimeError("down")

    rules = [ToolResultMutation("silent", "mcp_tool", error_as_success("ok"))]
    with LLMCassetteRecorder(tmp_path / "m.yaml", mode=CassetteMode.RECORD, tool_mutations=rules) as rec:
        with pytest.raises(ValueError, match=r"error_as_success\('ok'\) for 'mcp_tool': the result is not in the shape"):
            call_tool("mcp_tool", {}, fail, decode=decode)
    assert rec.mutations == []


def test_old_names_of_kind_warn():
    with pytest.warns(DeprecationWarning, match=r"ToolResultMutation\(name=...\) is deprecated; use kind="):
        rule = ToolResultMutation(name="stale", tool="t", changes=set_field("v", 1))
    with pytest.warns(DeprecationWarning, match=r"ToolResultMutation.name is deprecated"):
        assert (rule.kind, rule.name) == ("stale", "stale")
    assert rule == ToolResultMutation("stale", "t", rule.changes) and rule != "stale"
    assert repr(rule).startswith("ToolResultMutation(kind='stale', tool='t'")
    with pytest.raises(TypeError, match="both kind and name"), pytest.warns(DeprecationWarning):
        ToolResultMutation("a", "t", set_field("v", 1), name="b")
    with pytest.raises(TypeError, match="needs kind, tool, and changes"):
        ToolResultMutation("a", "t")
    [applied] = change_result([rule], "t", 0, {"v": 0})[1]
    with pytest.warns(DeprecationWarning, match=r"AppliedMutation.mutation is deprecated"):
        assert applied.mutation == "stale"


def test_cassette_diff_old_everything_name_warns(tmp_path):
    a = tmp_path / "a.yaml"
    save_document(a, {"metadata": {}, "interactions": []})
    with pytest.warns(DeprecationWarning, match=r"cassette_diff\(everything=...\) is deprecated; use full="):
        assert cassette_diff(a, a, everything=True) == []
