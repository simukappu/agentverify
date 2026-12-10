"""Tests for traces (Trace, Event, from_events) and temporal rules (assert_trajectory, agentverify.temporal)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from agentverify import ANY, MATCHES, Event, ExecutionResult, Handoff, TemporalRuleError, ToolCall, Trace, assert_trajectory, from_events
from agentverify import _checks
from agentverify.events import as_trace
from agentverify.temporal import after, before, call, event, eventually, never, once_per

GATEWAY = [
    {"kind": "tool_call", "name": "door.lock", "at": "2026-12-09T10:00:00Z", "decision": "needs_confirmation", "call_id": "A"},
    {"kind": "confirmation", "at": "2026-12-09T10:03:00Z", "confirmationId": "c1", "approved": True, "approver": "author"},
    {"kind": "tool_call", "name": "door.lock", "at": "2026-12-09T10:04:00Z", "decision": "allowed", "confirmation_id": "c1"},
    {"kind": "tool_call", "name": "door.read_lock", "at": "2026-12-09T10:04:05Z", "decision": "allowed"},
]

R1 = before(event("confirmation", approved=True, approver="author"), call("door.lock", decision="allowed"), same={"confirmationId": "confirmation_id"}, within=timedelta(minutes=10))
R3 = once_per(call("door.lock", decision="allowed"), key="confirmation_id")
R5 = after(call("door.lock", decision="allowed"), call("door.read_lock"), name="read back after a lock")
R6 = never(call("door.unlock"))


def _raised(trace, *rules) -> str:
    with pytest.raises(TemporalRuleError) as error:
        assert_trajectory(trace, *rules)
    return str(error.value)


def test_a_trace_that_keeps_every_rule():
    assert_trajectory(from_events(GATEWAY), R1, R3, R5, R6, eventually(event("confirmation")))


def test_every_violation_with_its_place_and_no_values():
    events = GATEWAY + [{"kind": "tool_call", "name": "door.lock", "at": "2026-12-09T10:20:00Z", "decision": "allowed", "confirmation_id": "c1"}, {"kind": "tool_call", "name": "door.unlock", "at": "2026-12-09T10:21:00Z"}]
    message = _raised(events, R1, R3, R5, R6, eventually(event("handoff")))
    assert message.splitlines() == [
        "5 temporal rule violations in a trace of 6 events",
        "",
        "  before(confirmation(approved=True, approver='author'), call door.lock(decision='allowed'), same confirmationId=confirmation_id, within 10m)",
        "    #4 call door.lock: no earlier confirmation(approved=True, approver='author')",
        "      whose confirmationId is this one's confirmation_id within 10m",
        "  once_per(call door.lock(decision='allowed'), confirmation_id)",
        "    #4 call door.lock: a second one with the same confirmation_id",
        "  read back after a lock",
        "    #4 call door.lock: no later call door.read_lock",
        "  never(call door.unlock)",
        "    #5 call door.unlock: it happened",
        "  eventually(handoff)",
        "    the trace: no handoff in the trace",
    ]
    twins = _raised([{"kind": "tool_call", "name": "pay", "decision": "denied"}], never(call("pay")), never(call("pay"), name="never(call pay)"))
    assert twins.count("  never(call pay)") == 2  # two rules with one title stay apart
    assert "c1" not in message  # the rule's own conditions are shown, never a value from the trace
    one = _raised(GATEWAY[:1] + GATEWAY[2:3], R1)
    assert one.startswith("1 temporal rule violation in a trace of 2 events")


def test_patterns_match_names_arguments_and_matchers():
    trace = Trace([Event("tool_call", "search", attributes={"arguments": {"q": "weather in Tokyo", "n": 3}}), Event("tool_call", "fetch")])
    assert_trajectory(trace, eventually(call("search", args={"q": MATCHES("Tokyo"), "n": ANY})), eventually(call()), never(call("search", args={"missing": ANY})))
    assert _raised(trace, never(call(args={"n": 3}))).splitlines()[-1] == "    #0 call search: it happened"
    assert "#1 call fetch" in _raised(trace, before(call("search"), call("fetch"), same={"arguments.q": "arguments.q"}))
    assert_trajectory(trace, before(call("search"), call("fetch")))
    assert "same arguments.q," in _raised(trace, after(call("search"), call("fetch"), same={"arguments.q": "arguments.q"}, within=timedelta(hours=1, seconds=5)))


def test_within_needs_times_and_counts_from_the_earlier_event():
    untimed = [{"kind": "approval"}, {"kind": "tool_call", "name": "pay"}]
    with pytest.raises(ValueError, match="needs the time of each event"):
        assert_trajectory(untimed, before(event("approval"), call("pay"), within=timedelta(minutes=1)))
    timed = [{"kind": "tool_call", "name": "pay", "at": 0}, {"kind": "approval", "at": 30}]
    assert "#0 call pay: no earlier approval within 1m" in _raised(timed, before(event("approval"), call("pay"), within=timedelta(minutes=1)))
    assert_trajectory(timed, after(call("pay"), event("approval"), within=timedelta(minutes=1)))
    assert "within 0s" in _raised(timed, after(call("pay"), event("approval"), within=timedelta(0)))


def test_once_per_needs_its_key():
    assert _raised([{"kind": "tool_call", "name": "door.lock"}], once_per(call("door.lock"), key="confirmation_id")).endswith("#0 call door.lock: it has no confirmation_id")


def test_rules_are_checked_for():
    with pytest.raises(ValueError, match="at least one rule"):
        assert_trajectory(GATEWAY)
    with pytest.raises(TypeError, match="rules from agentverify.temporal"):
        assert_trajectory(GATEWAY, lambda trace: None)


# -- Traces ----------------------------------------------------------------------


def test_a_trace_from_an_execution_result():
    # Handoffs read from the steps: a transfer_to_* call (step 0), then the supervisor acting again without one (step=None).
    result = ExecutionResult.from_dict({
        "steps": [
            {"index": 0, "agent": "supervisor", "tool_calls": [{"name": "transfer_to_research", "arguments": {}}]},
            {"index": 1, "agent": "research", "tool_calls": [{"name": "search", "arguments": {"q": "x"}, "result": "r", "call_id": "c"}]},
            {"index": 2, "agent": "supervisor", "tool_calls": [{"name": "finalize"}]},
        ],
        "final_output": "done",
    })
    trace = Trace.from_result(result)
    assert [e.describe() for e in trace] == ["call transfer_to_research", "handoff research", "call search", "handoff supervisor", "call finalize", "final output"]
    assert trace[2].attributes == {"arguments": {"q": "x"}, "result": "r", "error": None, "call_id": "c", "step": 1, "agent": "research"}
    assert repr(trace) == "Trace(6 events)" and len(trace) == 6 and trace[5].get("text") == "done"
    assert_trajectory(result, before(event("handoff", "research"), call("search")), before(event("handoff", "supervisor"), call("finalize")))
    assert "#0 call transfer_to_research" in _raised(result, before(event("handoff", "research"), call("transfer_to_research")))
    # A handoff whose agent never acts afterwards goes at the end.
    orphan = ExecutionResult.from_dict({"steps": [{"index": 0, "tool_calls": [{"name": "t"}]}], "handoffs": [{"from_agent": "a", "to_agent": "b"}]})
    assert [e.describe() for e in Trace.from_result(orphan)] == ["call t", "handoff b"]
    assert Trace.from_result(ExecutionResult.from_flat_tool_calls([ToolCall("t")])).events[0].attributes["agent"] is None
    from_results = ExecutionResult.from_dict({"steps": [{"index": 0, "tool_calls": [{"name": "a"}, {"name": "b"}], "tool_results": ['{"ok": true}'], "tool_results_meta": [{"is_error": False}]}]})
    assert [(e.get("result"), e.get("error")) for e in Trace.from_result(from_results)] == [('{"ok": true}', False), (None, None)]
    assert Trace.from_result(ExecutionResult.from_dict({"steps": [{"index": 0, "agent": Handoff("a", "b"), "tool_calls": [{"name": "t"}]}]}))[0].get("agent").startswith("Handoff(")


def test_from_events_reads_json_lines_and_times(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in GATEWAY) + "\n\n")
    trace = from_events(path)
    assert len(trace) == 4 and trace[1].get("approver") == "author" and trace[0].at == datetime(2026, 12, 9, 10, tzinfo=timezone.utc)
    assert as_trace(str(path))[3].name == "door.read_lock" and as_trace(trace) is trace
    times = from_events([{"kind": "a", "at": "2026-12-09T19:00:00+09:00"}, {"kind": "a", "at": "2026-12-09T10:00:00"}, {"kind": "a", "at": 1.5}, {"kind": "a", "at": datetime(2026, 1, 1)},
                         {"kind": "a", "at": "2026-12-09T10:00:00.123456789Z"}, {"kind": "a", "at": "2026-12-09 10:00+0900"}, {"kind": "a", "at": "2026-12-09"}])
    assert [e.at.utcoffset() for e in times] == [timedelta(hours=9), timedelta(0), timedelta(0), timedelta(0), timedelta(0), timedelta(hours=9), timedelta(0)]
    assert times[4].at.microsecond == 123456 and times[6].at == datetime(2026, 12, 9, tzinfo=timezone.utc)
    assert Event("a", at=datetime(2026, 1, 1)).at.tzinfo is timezone.utc
    assert as_trace([Event("a")])[0].kind == "a"
    for bad, message in [({"name": "x"}, "an event is an object with a 'kind'"), ({"kind": "a", "at": True}, "ISO 8601 text or epoch seconds, got True"), ({"kind": "a", "at": [1]}, "got list"), ({"kind": "a", "at": "yesterday"}, "got 'yesterday'")]:
        with pytest.raises(ValueError, match=message):
            from_events([bad])
    with pytest.raises(TypeError, match="expected a Trace"):
        as_trace(42)
    assert Event("a", attributes={"x": {"y": 1}}).get("x.y") == 1 and Event("a").get("x.y", "none") == "none"
    assert Event("tool_call", attributes={"result": '{"status": "ACTIVE"}'}).get("result.status") == "ACTIVE"
    assert Event("tool_call", attributes={"result": "{not json"}).get("result.status", "none") == "none"


def test_live_runs_record_it_with_its_tag():
    collector = _checks.start()
    try:
        assert_trajectory(GATEWAY, R6, tag="outer")
        assert_trajectory(GATEWAY, never(call("door.lock")), tag="outer")
    finally:
        _checks.stop()
    assert [(c.assertion, c.tag, c.passed) for c in collector.checks] == [("assert_trajectory#1", "outer", True), ("assert_trajectory#2", "outer", False)]


def test_review_fixes_for_traces_times_and_grouping():
    from agentverify.temporal import never

    # A handoff with no target, or agents that are not text, do not crash; a step-credited handoff follows the giver's later steps.
    odd = ExecutionResult.from_dict({"steps": [{"index": 0, "agent": "a", "tool_calls": []}, {"index": 1, "agent": Handoff("x", "y"), "tool_calls": [{"name": "t"}]}], "handoffs": [{"from_agent": "x"}, {"from_agent": "a", "to_agent": "b"}]})
    assert [e.describe() for e in Trace.from_result(odd)] == ["call t", "handoff", "handoff b"]
    adapter = ExecutionResult.from_dict({"steps": [{"index": 0, "agent": "A", "source": "llm", "tool_calls": []}, {"index": 1, "agent": "A", "source": "tool", "tool_calls": [{"name": "door.lock"}]}, {"index": 2, "agent": "B", "tool_calls": []}],
                                         "handoffs": [{"from_agent": "A", "to_agent": "B", "step": 0}]})
    assert [e.describe() for e in Trace.from_result(adapter)] == ["call door.lock", "handoff B"]
    # fromisoformat's own forms still load; a zone without a time is an error (the fallback also needs seconds for a fraction).
    from agentverify.events import _iso, _parse_time

    assert _parse_time("2026-12-09T10:00:00+09:00").utcoffset() == timedelta(hours=9)
    assert _iso("2026-12-09T10:00:00.5+0900") == "2026-12-09T10:00:00.500000+09:00" and _iso("2026-12-09 10:00Z") == "2026-12-09T10:00:00+00:00" and _iso("2026-12-09") == "2026-12-09"
    with pytest.raises(ValueError):
        _iso("2026-12-09+09:00")
    with pytest.raises(ValueError, match="with a zone needs a time"):
        from_events([{"kind": "a", "at": "2026-12-09+09:00"}])
    # Violations built outside assert_trajectory still group by rule.
    trace = Trace([Event("tool_call", "a"), Event("tool_call", "b")])
    message = str(TemporalRuleError(never(call("a")).check(trace) + never(call("b")).check(trace), 2))
    assert message.count("#0 call a") == 1 and message.count("#1 call b") == 1
