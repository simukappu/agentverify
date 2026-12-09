"""Tests for checking tool calls against Dogwood (and Cedar) policies: assert_tool_calls_authorized."""

from __future__ import annotations

from unittest.mock import patch

import pytest

pytest.importorskip("dogwood")

from agentverify import ExecutionResult, ToolAuthorizationError, ToolCall, assert_tool_calls_authorized, from_events
from agentverify import _checks
from agentverify.authorization import _rule_names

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
    assert _rule_names('permit(principal, action, resource);\n@id("x") @doc("d") forbid (principal, action, resource);') == ["0", "x"]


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
    with patch.object(dogwood.DogwoodAuthorizer, "is_authorized", return_value={"allowed": False, "errors": ["boom"], "determining_rules": [7]}):
        assert _denied(EVENTS[1:2], POLICIES, tools=TOOLS).violations[0] == {"position": 0, "tool_name": "ask_confirmation", "rules": ["7"], "reason": "Dogwood could not evaluate it"}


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
