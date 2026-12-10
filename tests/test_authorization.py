"""Tests for checking tool calls against Dogwood (and Cedar) policies: assert_tool_calls_authorized."""

from __future__ import annotations

from unittest.mock import patch

import pytest

pytest.importorskip("dogwood")

from agentverify import ExecutionResult, ToolAuthorizationError, ToolCall, assert_tool_calls_authorized, from_events
from agentverify import _checks
from agentverify.authorization import _attributes, _rule_names

TOOLS = [
    {"name": "door_lock", "description": "Lock a door", "inputSchema": {"type": "object", "properties": {"door": {"type": "string"}}, "required": ["door"]}},
    {"name": "ask_confirmation", "description": "Ask the owner", "inputSchema": {"type": "object", "properties": {"door": {"type": "string"}}}},
]

POLICIES = '''
// A lock needs a confirmation for the same door in the last 10 minutes.
@id("lock_after_confirmation")
permit(principal, action == Drupe::Action::"door_lock", resource)
when temporal { formerly within 10m Drupe::Action::"ask_confirmation"::response{ input.door: context.input.door } };

@id("ask")
permit(principal, action == Drupe::Action::"ask_confirmation", resource);
'''

EVENTS = [
    {"kind": "tool_call", "name": "door_lock", "at": "2026-12-09T10:00:00Z", "arguments": {"door": "front"}},
    {"kind": "tool_call", "name": "ask_confirmation", "at": "2026-12-09T10:01:00Z", "arguments": {"door": "front"}},
    {"kind": "confirmation", "at": "2026-12-09T10:02:00Z"},
    {"kind": "tool_call", "name": "door_lock", "at": "2026-12-09T10:04:00Z", "arguments": {"door": "front"}},
    {"kind": "tool_call", "name": "door_lock", "at": "2026-12-09T10:30:00Z", "arguments": {"door": "front"}},
    {"kind": "tool_call", "name": "door_unlock", "at": "2026-12-09T10:31:00Z", "arguments": {}},
]


def _denied(*args, **kwargs):
    with pytest.raises(ToolAuthorizationError) as error:
        assert_tool_calls_authorized(*args, **kwargs)
    return error.value


def test_each_call_is_decided_in_order_with_temporal_conditions():
    error = _denied(EVENTS, POLICIES, tools=TOOLS)
    assert [(v["position"], v["tool_name"], v["reason"]) for v in error.violations] == [
        (0, "door_lock", "no policy permits it"),
        (4, "door_lock", "no policy permits it"),
        (5, "door_unlock", "the action schema does not declare this tool"),
    ]
    assert str(error).splitlines()[:2] == ["3 tool calls denied by the policies", ""] and "front" not in str(error)
    assert_tool_calls_authorized(EVENTS[1:4], POLICIES, tools=TOOLS)


def test_forbid_rules_are_named_and_files_are_read(tmp_path):
    policies = tmp_path / "policy.dw"
    policies.write_text('permit(principal, action, resource);\n@id("no_back_door") forbid(principal, action == Drupe::Action::"door_lock", resource) when { context.input.door == "back" };')
    schema = tmp_path / "schema.cedarschema"
    import dogwood

    schema.write_text(dogwood.mcp_to_cedar_schema(TOOLS))
    error = _denied([{"kind": "tool_call", "name": "door_lock", "arguments": {"door": "back"}}], str(policies), str(schema))
    assert error.violations == [{"position": 0, "tool_name": "door_lock", "rules": ["no_back_door"], "reason": "a forbid policy denies it"}]
    assert "(rule no_back_door)" in str(error)
    assert_tool_calls_authorized([{"kind": "tool_call", "name": "door_lock", "arguments": {"door": "front"}}], policies, schema)
    assert _rule_names('permit(principal, action, resource)\n  when { true };\n@doc("see (x)")\n@id("x")\nforbid (principal, action, resource);') == ["0", "x"]
    # Ids come from the lowered policies, so strings that look like policies or comments do not shift them.
    tricky = '@id("a") permit(principal, action == Drupe::Action::"door_lock", resource) when { context.input.door != "https://x // forbid(" };\n@doc("see (x)") @id("b") forbid(principal, action == Drupe::Action::"door_lock", resource) when { context.input.door == "back" };'
    assert _denied([{"kind": "tool_call", "name": "door_lock", "arguments": {"door": "back"}}], tricky, tools=TOOLS).violations[0]["rules"] == ["b"]


def test_principals_resources_and_session_context():
    schema = '''namespace Home {
  entity User; entity Resource;
  type Session = { approved: Bool };
  action "door_lock" appliesTo { principal: [User], resource: [Resource], context: { input: { door: String }, session: Session } };
}'''
    policies = 'permit(principal == Home::User::"author", action == Home::Action::"door_lock", resource) when { context.session.approved };'
    calls = [{"kind": "tool_call", "name": "door_lock", "arguments": {"door": "front"}, "approved": True, "caller": "author"},
             {"kind": "tool_call", "name": "door_lock", "arguments": {"door": "front"}, "approved": False, "caller": "author"},
             {"kind": "tool_call", "name": "door_lock", "arguments": {"door": "front"}, "approved": True, "caller": None}]
    error = _denied(calls, policies, schema, principal=lambda e: e.get("caller") and {"type": "Home::User", "id": e.get("caller")}, context_for=lambda e, trace: {"approved": e.get("approved")})
    assert [(v["position"], v["reason"]) for v in error.violations] == [(1, "no policy permits it"), (2, "no principal for this call")]
    _denied(calls[:1], policies, schema, principal={"type": "Home::User", "id": "guest"}, context_for=lambda e, t: {"approved": True}, resource={"type": "Home::Resource", "id": "house"})
    with pytest.raises(ValueError, match="declares no 'session' context group"):
        assert_tool_calls_authorized(EVENTS[1:2], POLICIES, tools=TOOLS, context_for=lambda e, t: {"approved": True})
    assert_tool_calls_authorized(EVENTS[1:2], POLICIES, tools=TOOLS, context_for=lambda e, t: {})
    no_input = 'namespace Home { entity User; entity Resource; action "ping" appliesTo { principal: [User], resource: [Resource], context: {} }; }'
    assert_tool_calls_authorized([{"kind": "tool_call", "name": "ping"}], "permit(principal, action, resource);", no_input)


def test_dogwood_failures_are_denials():
    import dogwood

    bad = [{"kind": "tool_call", "name": "door_lock", "arguments": {"door": 5}}]  # not the type the schema declares
    assert _denied(bad, POLICIES, tools=TOOLS).violations[0]["reason"] == "Dogwood could not evaluate it"
    with patch.object(dogwood.DogwoodAuthorizer, "is_authorized", side_effect=dogwood.DogwoodError("x")):
        assert _denied(EVENTS[1:2], POLICIES, tools=TOOLS).violations[0]["reason"] == "Dogwood could not decide it (DogwoodError)"
    with patch.object(dogwood.DogwoodAuthorizer, "is_authorized", return_value=None):
        assert _denied(EVENTS[1:2], POLICIES, tools=TOOLS).violations[0]["reason"] == "Dogwood returned no decision"
    with patch.object(dogwood.DogwoodAuthorizer, "is_authorized", return_value={"allowed": False, "errors": ["boom"], "determining_rules": []}):
        assert _denied(EVENTS[1:2], POLICIES, tools=TOOLS).violations[0] == {"position": 0, "tool_name": "ask_confirmation", "rules": [], "reason": "Dogwood could not evaluate it"}
    with patch.object(dogwood.DogwoodAuthorizer, "is_authorized", return_value={"allowed": False, "errors": ["another policy"], "determining_rules": [7]}):
        assert _denied(EVENTS[1:2], POLICIES, tools=TOOLS).violations[0]["reason"] == "a forbid policy denies it"  # a forbid decided it


def test_usage_errors():
    with pytest.raises(ValueError, match="action schema, or the tools"):
        assert_tool_calls_authorized(EVENTS, POLICIES)
    with pytest.raises(ValueError, match="do not type-check"):
        assert_tool_calls_authorized(EVENTS, 'permit(principal, action == Drupe::Action::"nope", resource);', tools=TOOLS)


def test_an_execution_result_and_live_runs():
    result = ExecutionResult.from_flat_tool_calls([ToolCall("ask_confirmation", {"door": "front"}), ToolCall("door_lock", {"door": "front"})])
    assert_tool_calls_authorized(result, POLICIES, tools=TOOLS)  # no times: positions stand in, inside the window
    collector = _checks.start()
    try:
        assert_tool_calls_authorized(EVENTS, POLICIES, tools=TOOLS, tag="outer")
    finally:
        _checks.stop()
    assert [(c.assertion, c.tag, c.passed) for c in collector.checks] == [("assert_tool_calls_authorized#1", "outer", False)]


def test_a_policy_that_fails_to_evaluate_does_not_deny_what_another_permits():
    import dogwood

    # Validation rejects most such policies; a decision can still carry errors, and an allowed one stands, as in Cedar.
    real = dogwood.DogwoodAuthorizer.is_authorized

    def decide(self, event):
        decision = real(self, event)
        return None if decision is None else {**decision, "errors": ["a skipped policy"]}

    with patch.object(dogwood.DogwoodAuthorizer, "is_authorized", decide):
        assert_tool_calls_authorized(EVENTS[1:4], POLICIES, tools=TOOLS)  # the lock still sees the confirmation's response
        assert _denied(EVENTS[:1], POLICIES, tools=TOOLS).violations[0]["reason"] == "Dogwood could not evaluate it"


def test_only_the_calls_the_gateway_ran():
    from agentverify.temporal import call

    log = [dict(e, decision="needs_confirmation") if i == 0 else dict(e, decision="allowed") for i, e in enumerate(EVENTS[:4])]
    _denied(log, POLICIES, tools=TOOLS)
    assert_tool_calls_authorized(log, POLICIES, tools=TOOLS, calls=call(decision="allowed"))


def test_results_the_schema_declares_reach_temporal_conditions():
    schema = '''namespace Home {
  entity User; entity Resource;
  type AskInput = { door: String };
  type AskOutput = { approved: Bool };
  type AskContext = { input: AskInput, output?: AskOutput };
  type LockContext = { input: { door: String } };
  action "ask_confirmation" appliesTo { principal: [User], resource: [Resource], context: AskContext };
  action "door_lock" appliesTo { principal: [User], resource: [Resource], context: LockContext };
}'''
    policies = '''permit(principal, action == Home::Action::"ask_confirmation", resource);
@id("approved") permit(principal, action == Home::Action::"door_lock", resource)
when temporal { formerly within 10m Home::Action::"ask_confirmation"::response{ input.door: context.input.door, output.approved: true } };'''
    def run(approved):
        return [{"kind": "tool_call", "name": "ask_confirmation", "at": 0, "arguments": {"door": "front"}, "result": {"approved": approved, "note": "not declared"}},
                {"kind": "tool_call", "name": "door_lock", "at": 60, "arguments": {"door": "front"}}]
    assert_tool_calls_authorized(run(True), policies, schema)
    assert _denied(run(False), policies, schema).violations[0]["position"] == 1


def test_a_response_dogwood_rejects_is_a_denial():
    import dogwood

    calls = iter([{"index": 0, "timestamp": 0, "verdict": "allow", "allowed": True, "determining_rules": [0], "errors": []}, dogwood.DogwoodError("bad response")])

    def decide(self, event):
        outcome = next(calls)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with patch.object(dogwood.DogwoodAuthorizer, "is_authorized", decide):
        assert _denied(EVENTS[1:2], POLICIES, tools=TOOLS).violations[0]["reason"] == "Dogwood could not record its response (DogwoodError)"


def test_record_types_are_found_through_common_types():
    common = {"Ctx": {"type": "Record", "attributes": {"input": {}}}, "Alias": {"type": "Ctx"}, "Loop": {"type": "Loop"}}
    assert set(_attributes({"type": "EntityOrCommon", "name": "Alias"}, common)) == {"input"}
    assert _attributes({"type": "Unknown"}, common) == {} and _attributes(None, common) == {} and _attributes({"type": "Loop"}, common) == {}


def test_a_failed_call_is_recorded_as_an_error_not_a_response():
    failed = [dict(EVENTS[1], error=True), EVENTS[3]]  # the confirmation failed: the lock has no response to look back on
    assert _denied(failed, POLICIES, tools=TOOLS).violations[0]["position"] == 1
    assert_tool_calls_authorized([dict(EVENTS[1], error=False), EVENTS[3]], POLICIES, tools=TOOLS)


def test_review_fixes_for_calls_ids_output_and_namespaces():
    from agentverify.temporal import call, event

    with pytest.raises(ValueError, match="calls= asks for decision, which none of the trace's tool calls has"):
        assert_tool_calls_authorized(EVENTS, POLICIES, tools=TOOLS, calls=call(decision="allowed"))
    assert_tool_calls_authorized(EVENTS[1:2], POLICIES, tools=TOOLS, calls=call("door_lock"))  # no lock in this run: nothing to decide, and that is fine
    with pytest.raises(TypeError, match="tool-call pattern"):
        assert_tool_calls_authorized(EVENTS, POLICIES, tools=TOOLS, calls=event("confirmation"))
    assert _rule_names('@id("a\\"b") permit (principal, action, resource);\n  @id("c")\n  forbid (principal, action, resource);') == ['a"b', "c"]
    schema = """namespace Home {
  entity User; entity Resource;
  type AskOutput = { approved: Bool };
  type AskContext = { input: { door: String }, output?: Home::AskOutput };
  action "ask" appliesTo { principal: [User], resource: [Resource], context: Home::AskContext };
  action "lock" appliesTo { principal: [User], resource: [Resource], context: { input: { door: String } } };
}"""
    policies = """permit(principal, action == Home::Action::"ask", resource);
permit(principal, action == Home::Action::"lock", resource)
when temporal { formerly within 10m Home::Action::"ask"::response{ input.door: context.input.door, output.approved: true } };"""
    run = [{"kind": "tool_call", "name": "ask", "at": 0, "arguments": {"door": "front"}, "result": '{"approved": true}'},
           {"kind": "tool_call", "name": "lock", "at": 60, "arguments": {"door": "front"}}]
    assert_tool_calls_authorized(run, policies, schema)  # a JSON-text result reaches the temporal condition, through a qualified common type


def test_a_tool_called_with_no_arguments():
    # Dogwood drops an empty input record; with tools=, input is optional for a tool with no required argument.
    tools = TOOLS + [{"name": "get_user_info", "description": "Who is calling", "inputSchema": {"type": "object", "properties": {}}},
                     {"name": "list_doors", "description": "Every door", "inputSchema": {"json": {"type": "object"}}}]
    calls = [{"kind": "tool_call", "name": "get_user_info", "arguments": {}}, {"kind": "tool_call", "name": "list_doors"},
             {"kind": "tool_call", "name": "ask_confirmation", "arguments": {}}]
    assert_tool_calls_authorized(calls, "permit(principal, action, resource);", tools=tools)
    # A tool with a required argument still needs it.
    error = _denied([{"kind": "tool_call", "name": "door_lock", "arguments": {}}], "permit(principal, action, resource);", tools=tools)
    assert error.violations[0]["reason"] == "Dogwood could not evaluate it"
    # A generated shape agentverify does not recognize is an error, not a silent pass.
    with patch("dogwood.mcp_to_cedar_schema", return_value="namespace Drupe { }"):
        with pytest.raises(ValueError, match="get_user_info"):
            assert_tool_calls_authorized(calls, "permit(principal, action, resource);", tools=tools[2:3])
