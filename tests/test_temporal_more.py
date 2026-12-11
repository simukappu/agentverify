"""Tests for the rules and conditions added after 0.12.0: never_after, never_between, exclusive, AGE_AT_MOST, matchers in names, model_output events, and check_trajectory."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agentverify import (
    BETWEEN, GE, GT, LE, LT, MATCHES, NONE_OF, ONE_OF, ExecutionResult, Step, TemporalRuleError, ToolCall, Trace,
    assert_tool_calls, assert_trajectory, check_trajectory, from_events,
)
from agentverify.temporal import AGE_AT_MOST, Violation, call, event, exclusive, never, never_after, never_between


def _violations(trace, *rules):
    with pytest.raises(TemporalRuleError) as error:
        assert_trajectory(trace, *rules)
    return error.value.violations


# --- never_after / never_between ---------------------------------------------

ANSWER = [
    {"kind": "tool_call", "name": "search", "run": "r1"},
    {"kind": "answer", "run": "r1"},
    {"kind": "tool_call", "name": "search", "run": "r2"},
    {"kind": "tool_call", "name": "search", "run": "r1"},
    {"kind": "tool_call", "name": "notify", "run": "r1"},
]


def test_never_after():
    rule = never_after(event("answer"), call(), name="no tool call after the answer")
    violations = _violations(from_events(ANSWER), rule)
    assert [v.position for v in violations] == [2, 3, 4]
    assert violations[0].reason == "it came after answer #1"
    assert violations[0].rule_name == "no tool call after the answer"
    # same= ties the later event to its trigger: only the same run's calls.
    tied = _violations(from_events(ANSWER), never_after(event("answer"), call(), same={"run": "run"}))
    assert [v.position for v in tied] == [3, 4]
    assert tied[0].reason == "it came after answer #1 whose run is this one's run"
    assert tied[0].rule.startswith("never_after(answer, call, same run)")
    assert_trajectory(from_events(ANSWER[:2]), never_after(event("answer"), call()))


def test_never_after_within_and_one_violation_per_event():
    trace = from_events([
        {"kind": "expired", "at": "2026-12-10T10:00:00Z"},
        {"kind": "expired", "at": "2026-12-10T10:01:00Z"},
        {"kind": "tool_call", "name": "lock", "at": "2026-12-10T10:03:00Z"},
        {"kind": "tool_call", "name": "lock", "at": "2026-12-10T11:00:00Z"},
    ])
    violations = _violations(trace, never_after(event("expired"), call("lock"), within=timedelta(minutes=5)))
    assert [(v.position, v.reason) for v in violations] == [(2, "it came after expired #0 within 5m")]
    with pytest.raises(ValueError):
        check_trajectory(from_events([{"kind": "expired"}, {"kind": "tool_call", "name": "lock"}]), never_after(event("expired"), call("lock"), within=timedelta(minutes=5)))


def test_never_between():
    trace = from_events([
        {"kind": "expired", "door": "front"},
        {"kind": "tool_call", "name": "lock", "door": "front"},
        {"kind": "confirmation", "door": "back"},
        {"kind": "tool_call", "name": "lock", "door": "front"},
        {"kind": "confirmation", "door": "front"},
        {"kind": "tool_call", "name": "lock", "door": "front"},
    ])
    rule = never_between(event("expired"), event("confirmation"), call("lock"))
    violations = _violations(trace, rule)
    assert [v.position for v in violations] == [1]  # any confirmation closes the window, the back door's too
    assert violations[0].reason == "it came after expired #0, with no confirmation in between"
    assert rule.title == "never_between(expired, confirmation, call lock)"
    tied = never_between(event("expired"), event("confirmation"), call("lock"), same={"door": "door"})
    assert [v.position for v in _violations(trace, tied)] == [1, 3]  # only the front door's confirmation closes it
    # With no close, the window runs to the end of the trace.
    assert [v.position for v in _violations(from_events([{"kind": "expired"}, {"kind": "tool_call", "name": "lock"}]), rule)] == [1]


# --- exclusive ----------------------------------------------------------------

def test_exclusive():
    rule = exclusive(event("run_started"), event("run_ended"), key="run_id", name="one thinking run at a time")
    assert_trajectory(from_events([
        {"kind": "run_started", "run_id": 1}, {"kind": "tool_call", "name": "search"}, {"kind": "run_ended", "run_id": 1},
        {"kind": "run_started", "run_id": 2}, {"kind": "run_ended", "run_id": 2},
        {"kind": "run_started", "run_id": 3},  # never ends: fine by default
    ]), rule)
    violations = _violations(from_events([
        {"kind": "run_started", "run_id": 1},
        {"kind": "run_started", "run_id": 2},       # overlaps run 1
        {"kind": "run_ended", "run_id": 1},
        {"kind": "run_started", "run_id": 2},       # run 2 again before it ended
        {"kind": "run_started"},                    # no key
        {"kind": "run_ended"},                      # an end with no key closes nothing
        {"kind": "run_ended", "run_id": 2},
        {"kind": "run_started", "run_id": 4},
    ]), rule)
    assert [(v.position, v.reason) for v in violations] == [
        (1, "it starts while #0 with another run_id has not ended"),
        (3, "it starts again before the run ended with the same run_id"),
        (4, "it has no run_id"),
    ]
    strict = exclusive(event("run_started"), event("run_ended"), key="run_id", require_end=True)
    assert strict.title == "exclusive(run started, run ended, run_id, require_end)"
    assert [(v.position, v.reason) for v in _violations(from_events([{"kind": "run_started", "run_id": 1}]), strict)] == [
        (0, "no run ended with the same run_id before the trace ends")]


# --- conditions: comparisons, ONE_OF / NONE_OF, AGE_AT_MOST, names ------------

def test_comparison_matchers():
    assert LT(3) == 2 and not LT(3) == 3 and LE(3) == 3 and GT(3) == 4 and GE(3) == 3 and not GE(3) == 2.5
    assert BETWEEN(1, 30) == 30 and not BETWEEN(1, 30) == 31
    assert LT("2026-12-10T10:00:00Z") == "2026-12-10T18:59:00+09:00"
    assert GE(datetime(2026, 12, 10, tzinfo=timezone.utc)) == "2026-12-10T00:00:00Z"
    # Not a number or a time, a bool, or the other kind: no match.
    assert not LT(3) == "2" and not LT(3) == True and not LT(3) == "2026-12-10" and not LT("2026-12-10") == 1 and not LT(3) == None
    assert LT(3) != 3 and not LT(3) != 2
    assert repr(BETWEEN(1, 30)) == "BETWEEN(1, 30)"
    for bad in (lambda: LT("soon"), lambda: LT(True), lambda: BETWEEN(1, "2026-12-10"), lambda: BETWEEN(5, 1)):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(TypeError):
        hash(LT(1))
    # They work in tool-call arguments too.
    assert_tool_calls(ExecutionResult(tool_calls=[ToolCall("renew", {"days": 14})]), [ToolCall("renew", {"days": BETWEEN(1, 30)})])


def test_one_of_and_none_of():
    assert ONE_OF("a", MATCHES("^b")) == "bc" and not ONE_OF("a") == "b" and ONE_OF("a") != "b"
    assert NONE_OF("a", "b") == "c" and not NONE_OF("a", "b") == "a"
    assert repr(NONE_OF("a", "b")) == "NONE_OF('a', 'b')"
    with pytest.raises(ValueError):
        ONE_OF()
    trace = from_events([{"kind": "tool_call", "name": "observe.read", "caller": "Observation"}, {"kind": "tool_call", "name": "door.lock", "caller": "Observation"}])
    rule = never(call(NONE_OF("observe.read", "observe.list"), caller="Observation"))
    violations = _violations(trace, rule)
    assert [v.position for v in violations] == [1]
    assert violations[0].rule == "never(call NONE_OF('observe.read', 'observe.list')(caller='Observation'))"
    # A name matcher works in event() too.
    assert [v.position for v in _violations(trace, never(event("tool_call", ONE_OF("door.lock"))))] == [1]


def test_age_at_most():
    fresh = AGE_AT_MOST(timedelta(minutes=15))
    trace = from_events([
        {"kind": "tool_call", "name": "presence", "at": "2026-12-10T10:00:00Z", "result": '{"observed_at": "2026-12-10T09:50:00Z"}'},
        {"kind": "tool_call", "name": "presence", "at": "2026-12-10T10:00:00Z", "result": {"observed_at": "2026-12-10T09:30:00Z"}},
        {"kind": "tool_call", "name": "presence", "at": "2026-12-10T10:00:00Z", "result": {"observed_at": "2026-12-10T10:05:00Z"}},  # in the future
        {"kind": "tool_call", "name": "presence", "at": "2026-12-10T10:00:00Z", "result": {"observed_at": "yesterday"}},
        {"kind": "tool_call", "name": "presence", "at": "2026-12-10T10:00:00Z", "result": {"observed_at": True}},
        {"kind": "tool_call", "name": "presence", "at": "2026-12-10T10:00:00Z", "result": {}},
    ])
    stale = [i for i, e in enumerate(trace) if not call("presence", **{"result.observed_at": fresh}).matches(e)]
    assert stale == [1, 2, 3, 4, 5]
    assert repr(fresh) == "AGE_AT_MOST(15m)"
    with pytest.raises(ValueError):
        call("presence", **{"result.observed_at": fresh}).matches(from_events([{"kind": "tool_call", "name": "presence", "result": {"observed_at": 0}}])[0])
    with pytest.raises(ValueError):
        AGE_AT_MOST(15)
    with pytest.raises(ValueError):
        AGE_AT_MOST(timedelta(minutes=-1))


# --- model_output events and check_trajectory ---------------------------------

def test_model_output_events():
    result = ExecutionResult(steps=[
        Step(index=0, tool_calls=[ToolCall("search", {"q": "x"})], output="Let me look.", agent="a"),
        Step(index=1, output="It is sunny."),
        Step(index=2, tool_calls=[ToolCall("notify", {})]),
        Step(index=3, source="probe", output="user data"),
    ], final_output="It is sunny.")
    plain = Trace.from_result(result)
    assert [e.kind for e in plain] == ["tool_call", "tool_call", "final_output"]
    events = Trace.from_result(result, outputs=True)
    assert [(e.kind, e.name) for e in events] == [("model_output", None), ("tool_call", "search"), ("model_output", None), ("tool_call", "notify"), ("final_output", None)]
    assert events[0].attributes == {"text": "Let me look.", "step": 0, "agent": "a", "tool_calls": 1}
    rule = never_after(event("model_output", text=MATCHES("sunny")), call())
    assert [v.position for v in check_trajectory(events, rule)] == [3]


def test_check_trajectory():
    trace = from_events(ANSWER)
    found = check_trajectory(trace, never(call("notify"), name="no notify"), never(call("search")))
    assert all(isinstance(v, Violation) for v in found)
    assert [(v.index, v.rule_name, v.position) for v in found] == [(0, "no notify", 4), (1, None, 0), (1, None, 2), (1, None, 3)]
    assert check_trajectory(trace, never(call("pay"))) == []
    with pytest.raises(ValueError):
        check_trajectory(trace)
    with pytest.raises(TypeError):
        check_trajectory(trace, "never pay")


# --- review fixes ---------------------------------------------------------------

def test_exclusive_when_the_start_pattern_also_matches_the_end():
    rule = exclusive(event("run"), event("run", phase="end"), key="id")
    assert check_trajectory(from_events([{"kind": "run", "id": 1}, {"kind": "run", "id": 1, "phase": "end"}, {"kind": "run", "id": 2}]), rule) == []
    # Matching both with no run of that key open starts one.
    found = check_trajectory(from_events([{"kind": "run", "id": 1}, {"kind": "run", "id": 2, "phase": "end"}]), rule)
    assert [(v.position, v.reason) for v in found] == [(1, "it starts while #0 with another id has not ended")]


def test_model_output_events_count_the_steps_tool_calls():
    result = ExecutionResult(steps=[Step(index=0, tool_calls=[ToolCall("search", {})], output="Let me look."), Step(index=1, output="Sunny.")], final_output="Sunny.")
    events = Trace.from_result(result, outputs=True)
    assert [e.get("tool_calls") for e in events if e.kind == "model_output"] == [1, 0]
    assert check_trajectory(events, never_after(event("model_output", tool_calls=0), call())) == []


def test_times_in_values_are_read_strictly_and_never_crash():
    at = {"kind": "c", "at": "2026-12-10T10:00:00Z"}
    for bad in (10**20, -(10**20), "20261210", True, None, [1]):
        assert not event("c", o=AGE_AT_MOST(timedelta(minutes=1))).matches(from_events([{**at, "o": bad}])[0])
    assert event("c", o=AGE_AT_MOST(timedelta(minutes=1))).matches(from_events([{**at, "o": 1796896770}])[0])  # epoch seconds, 30 s before
    assert not GE("2026-01-01") == "20261210" and GE("2026-01-01") == "2026-12-10"
    with pytest.raises(TypeError):
        AGE_AT_MOST(timedelta(minutes=1)) == "2026-12-10T10:00:00Z"
    with pytest.raises(TypeError):
        hash(AGE_AT_MOST(timedelta(minutes=1)))


def test_a_name_matcher_needs_a_name():
    trace = from_events([{"kind": "confirmation"}, {"kind": "confirmation", "name": "maybe"}])
    assert [v.position for v in check_trajectory(trace, never(event("confirmation", NONE_OF("ok"))))] == [1]


def test_never_after_stops_at_the_window_and_after_the_first_trigger():
    trace = from_events([
        {"kind": "expired", "at": "2026-12-10T10:00:00Z"},
        {"kind": "tool_call", "name": "lock", "at": "2026-12-10T11:00:00Z"},
        {"kind": "tool_call", "name": "lock"},  # no time, but past the window already
    ])
    assert check_trajectory(trace, never_after(event("expired"), call("lock"), within=timedelta(minutes=5))) == []
    answers = from_events([{"kind": "answer"}, {"kind": "answer"}, {"kind": "tool_call", "name": "x"}])
    assert [(v.position, v.reason) for v in check_trajectory(answers, never_after(event("answer"), call()))] == [(2, "it came after answer #0")]


def test_matching_finds_the_events_a_pattern_matches():
    trace = from_events(ANSWER)
    assert [e.get("run") for e in trace.matching(call("search"))] == ["r1", "r2", "r1"]
    assert trace.matching(event("final_output")) == []
    assert trace.count(event("answer")) == 0  # Sequence.count compares events, which is why matching exists
    with pytest.raises(TypeError):
        trace.matching("answer")


def test_paths_reach_into_lists():
    from agentverify import Event
    from agentverify.temporal import after, before, once_per

    e = Event("tool_call", "x", attributes={"result": '{"items": [{"status": "a"}, {"status": "b"}]}', "plain": {"k": [1, 2], "0": "zero"}})
    assert e.get("result.items[0].status") == "a" and e.get("result.items[-1].status") == "b" and e.get("plain.k[1]") == 2
    assert e.get("result.items[5].status", "none") == "none" and e.get("plain[0]", "none") == "none" and e.get("plain.k[0].x", "none") == "none"
    assert e.get("plain.0") == "zero"  # a key that is a number is still a key
    assert e.get("result.items[0].status[0]", "none") == "none"  # text is not a list
    for bad in ("result.items[*].status", "a..b", ".a", "a.", ""):
        assert e.get(bad, "none") == "none"  # a lookup only reads; rules check their paths when written
    # A key that holds brackets itself is read as it is.
    odd = Event("x", attributes={"tags[]": ["a"], "meta[id]": 7, "items[0]": "literal", "items": ["first"], "a[0]b": 1})
    assert odd.get("tags[]") == ["a"] and odd.get("meta[id]") == 7 and odd.get("items[0]") == "literal" and odd.get("a[0]b") == 1
    assert Event("x", attributes={"items": ["first"]}).get("items[0]") == "first"
    # A bad path fails when the rule is written, not when an event reaches it.
    with pytest.raises(ValueError):
        never(call("unlock", where={"result.items[*].ok": False}))
    for build in (lambda: once_per(call("x"), key="a..b"), lambda: exclusive(event("s"), event("e"), key=""),
                  lambda: before(call("a"), call("b"), same={"x..y": "z"}), lambda: after(call("a"), call("b"), same={"x": ".z"})):
        with pytest.raises(ValueError):
            build()
    assert call("x", **{"result.items[1].status": "b"}).matches(e)


def test_where_takes_conditions_on_dotted_paths():
    e = from_events([{"kind": "tool_call", "name": "presence", "at": "2026-12-10T10:00:00Z", "decision": "allowed", "result": {"status": "known", "observed_at": "2026-12-10T09:55:00Z"}}])[0]
    assert call("presence", where={"result.status": "known", "result.observed_at": AGE_AT_MOST(timedelta(minutes=15))}, decision="allowed").matches(e)
    assert not call("presence", where={"result.status": "unknown"}).matches(e)
    assert event("tool_call", "presence", where={"result.status": ONE_OF("known")}).matches(e)
    assert call("presence", where={"result.status": "known"}).describe() == "call presence(result.status='known')"
    with pytest.raises(ValueError):
        call("presence", where={"decision": "allowed"}, decision="denied")
    with pytest.raises(ValueError):
        call("x", args={"city": "A"}, where={"arguments.city": "B"})
    with pytest.raises(TypeError, match="where="):
        event("visit", where="kitchen")
    assert event("visit", where={"where": "kitchen"}).matches(from_events([{"kind": "visit", "where": "kitchen"}])[0])


def test_rule_coverage_finds_rules_that_checked_nothing():
    from agentverify import RuleCoverage, rule_coverage
    from agentverify.temporal import after, before, eventually, once_per

    trace = from_events([{"kind": "tool_call", "name": "presence"}, {"kind": "tool_call", "name": "presence"}, {"kind": "run_started", "run_id": 1}])
    rules = [
        before(call("presence"), event("final_output"), name="read presence before answering"),
        after(call("presence"), call("notify")),
        never(call("unlock")),
        eventually(call("presence")),
        once_per(call("lock"), key="id"),
        never_after(event("answer"), call()),
        never_between(event("expired"), event("confirmation"), call("lock")),
        exclusive(event("run_started"), event("run_ended"), "run_id"),
    ]
    found = rule_coverage(trace, *rules)
    assert all(isinstance(c, RuleCoverage) for c in found)
    assert [(c.index, dict(c.counts), c.vacuous) for c in found] == [
        (0, {"first": 2, "then": 0}, True),
        (1, {"trigger": 2, "then": 0}, False),
        (2, {"pattern": 0}, False),
        (3, {"pattern": 2}, False),
        (4, {"pattern": 0}, True),
        (5, {"trigger": 0, "pattern": 2}, True),
        (6, {"open": 0, "close": 0, "pattern": 0}, True),
        (7, {"start": 1, "end": 0}, False),
    ]
    assert found[0].rule_name == "read presence before answering" and found[1].rule_name is None
    assert found[0].rule == "read presence before answering"
    with pytest.raises(ValueError):
        rule_coverage(trace)
    with pytest.raises(TypeError):
        rule_coverage(trace, "a rule")
