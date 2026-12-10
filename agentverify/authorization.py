"""Check the tool calls in a trace against the policies that authorize them at run time: ``assert_tool_calls_authorized``.

The policies are Dogwood: Cedar policies, which Dogwood evaluates as they are, plus temporal conditions (``when temporal { formerly within 10m ... }``) over the calls before each one. The same policy file a tool gateway enforces (a Strands ``DogwoodAuthorization`` handler, AgentCore Policy) can then be checked against recorded runs in a test. Each call is decided by Dogwood itself (the ``dogwood-aws`` package): request by request, in the order of the trace, with each allowed call's response recorded so later temporal conditions can see it.

Dogwood looks only at what came before each call. A rule about what must follow (a read-back after a lock) is an ``agentverify.temporal`` rule. Provisional until 1.1.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from agentverify._checks import checked
from agentverify.events import TOOL_CALL, Event, Trace, _json_value

EntityRef = Mapping[str, str]
_ANNOTATION = re.compile(r'^@(\w+)\(\s*"((?:[^"\\]|\\.)*)"\s*\)\s*$')
_POLICY = re.compile(r"^(permit|forbid)\s*\(")


def _dogwood() -> Any:
    try:
        import dogwood
    except ImportError as exc:  # pragma: no cover — the extra is installed in the test environment
        raise ImportError('assert_tool_calls_authorized needs Dogwood: pip install "agentverify[dogwood]"') from exc
    return dogwood


def _source(value: Union[str, Path], extensions: Sequence[str]) -> str:
    """The text of *value*: a file when it is a path or ends with one of *extensions*, else the text itself."""
    if isinstance(value, Path) or (isinstance(value, str) and value.endswith(tuple(extensions)) and "\n" not in value):
        return Path(value).read_text(encoding="utf-8")
    return value


_LEADING_ANNOTATION = re.compile(r'^\s*@(\w+)\(\s*"((?:[^"\\]|\\.)*)"\s*\)\s*')


def _rule_names(lowered: str) -> list[str]:
    """Each policy's ``@id``, or its position when it has none, from the Cedar that Dogwood lowers the policies to, in the order Dogwood numbers the deciding rules. Annotations may share the policy's line."""
    names: list[str] = []
    identifier: Optional[str] = None
    for line in lowered.splitlines():
        rest = line
        while True:
            annotation = _LEADING_ANNOTATION.match(rest)
            if not annotation:
                break
            if annotation.group(1) == "id":
                identifier = json.loads(f'"{annotation.group(2)}"')
            rest = rest[annotation.end():]
        if _POLICY.match(rest.lstrip()):
            names.append(identifier or str(len(names)))
            identifier = None
    return names


def _attributes(shape: Any, common: Mapping[str, Any]) -> dict[str, Any]:
    """The attributes of a record type in Cedar's JSON schema, through common-type references."""
    for _ in range(16):  # a reference chain, not a cycle
        if not isinstance(shape, Mapping):
            return {}
        if shape.get("type") == "Record":
            return dict(shape.get("attributes") or {})
        name = shape.get("name") if shape.get("type") in ("EntityOrCommon", "CommonType") else shape.get("type")
        if name not in common:
            return {}
        shape = common[name]
    return {}


def _allow_absent_input(schema: str, tools: Sequence[Mapping[str, Any]]) -> str:
    """The generated schema with ``input`` optional for every tool whose arguments are all optional, as Strands' ``DogwoodAuthorization`` does.

    Dogwood drops an empty record from a request, so a call with no arguments arrives with no ``input`` group, which a required ``input`` would deny. A tool with a required argument keeps ``input`` required: an empty call there is a real mismatch.
    """
    for tool in tools:
        spec = tool.get("inputSchema") or {}
        if (spec.get("json", spec) or {}).get("required"):
            continue
        name = re.escape(str(tool.get("name")))
        relaxed, found = re.subn(rf"\binput: {name}Input(?=[,\s])", f"input?: {tool.get('name')}Input", schema)
        if found != 1:
            raise ValueError(f"expected one 'input: {tool.get('name')}Input' in the schema Dogwood generated, found {found}; this dogwood-aws generates a shape agentverify does not know")
        schema = relaxed
    return schema


def _now(timestamp: int) -> dict[str, Any]:
    moment = datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"__extn": {"fn": "datetime", "arg": moment}}


class _Gateway:
    """A Dogwood authorizer, and what it needs to turn trace events into its requests."""

    def __init__(self, policies: str, action_schema: str, principal: Any, resource: Optional[EntityRef]) -> None:
        dogwood = _dogwood()
        report = dogwood.validate(policies, action_schema)
        if report["errors"]:
            raise ValueError("the policies do not type-check against the action schema: " + "; ".join(e["message"] for e in report["errors"]))
        self.authorizer = dogwood.DogwoodAuthorizer(policies, action_schema)
        artifacts = dogwood.lower(policies, action_schema)
        self.names = _rule_names(artifacts["cedar_policies"])
        lowered = json.loads(artifacts["cedar_schema_json"])
        self.groups: dict[str, set[str]] = {}
        self.outputs: dict[str, set[str]] = {}
        entity_types: set[str] = set()
        self.prefix = ""
        common: dict[str, Any] = {}  # by bare and by qualified name
        for namespace, declaration in lowered.items():
            for name, shape in declaration.get("commonTypes", {}).items():
                common.setdefault(name, shape)
                common[f"{namespace}::{name}" if namespace else name] = shape
        for namespace, declaration in lowered.items():
            prefix = f"{namespace}::" if namespace else ""
            entity_types.update(prefix + name for name in declaration.get("entityTypes", {}))
            for action, spec in declaration.get("actions", {}).items():
                context = _attributes(spec.get("appliesTo", {}).get("context"), common)
                self.groups[action] = set(context)
                self.outputs[action] = set(_attributes(context.get("output"), common))
                self.prefix = prefix
        self.actions = {action.rsplit("::", 1)[-1].strip('"'): action for action in self.authorizer.actions}
        self.principal = principal if principal is not None else {"type": f"{self.prefix}User", "id": "anonymous"}
        default_resource = "Resource" if f"{self.prefix}Resource" in entity_types else "Gateway"
        self.resource = resource or {"type": f"{self.prefix}{default_resource}", "id": "agent"}

    def principal_of(self, event: Event) -> Any:
        return self.principal(event) if callable(self.principal) else self.principal


@checked
def assert_tool_calls_authorized(
    source: Any,
    policies: Union[str, Path],
    action_schema: Union[str, Path, None] = None,
    *,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    principal: Union[EntityRef, Callable[[Event], Optional[EntityRef]], None] = None,
    resource: Optional[EntityRef] = None,
    context_for: Optional[Callable[[Event, Trace], Mapping[str, Any]]] = None,
    calls: Any = None,
    tag: Optional[str] = None,
) -> None:
    """Verify that the policies allow every tool call in a trace, deciding each in order as the gateway would.

    Args:
        source: A ``Trace``, an ``ExecutionResult``, a JSON Lines path, or events (see ``from_events``). Its ``tool_call`` events are decided; other events are not.
        policies: Dogwood (or plain Cedar) policies: the text, or a ``.dw`` / ``.cedar`` file.
        action_schema: The Cedar action schema the policies are written against: the text, or a ``.cedarschema`` file.
        tools: Instead of ``action_schema``, the tools as MCP describes them (``{"name", "description", "inputSchema"}``), from which Dogwood generates the schema (namespace ``Drupe``, resource ``Gateway``).
        principal: Who makes each call: an entity (``{"type": "User", "id": "author"}``) or a function of the event. Default: the schema's ``User::"anonymous"``.
        resource: The resource of each call. Default: the schema's ``Resource`` (or ``Gateway``) ``"agent"``.
        context_for: A function of the call event and the trace returning more context, read by a policy as ``context.session.<field>`` (the action must declare a ``session`` context group). For facts outside the call, such as the approval a person gave.
        calls: Which tool calls to decide, as an ``agentverify.temporal`` pattern (``call(decision="allowed")``): in a gateway's log, the calls it ran, not the ones it held back. Default: every ``tool_call`` event.

    Raises:
        ToolAuthorizationError: With every call the policies denied, a call to a tool the schema does not declare, and a call Dogwood could not decide (fail-closed).
        ValueError: When neither or both of ``action_schema`` and ``tools`` are given, or the policies do not type-check.
    """
    __tracebackhide__ = True
    from agentverify.errors import ToolAuthorizationError
    from agentverify.events import as_trace

    if (action_schema is None) == (tools is None):
        raise ValueError("give the action schema, or the tools to generate it from (not both)")
    dogwood = _dogwood()
    policy_text = _source(policies, (".dw", ".cedar"))
    if action_schema is not None:
        schema = _source(action_schema, (".cedarschema",))
    else:
        tools = [dict(t) for t in tools or []]
        schema = _allow_absent_input(dogwood.mcp_to_cedar_schema(tools), tools)
    gateway = _Gateway(policy_text, schema, principal, resource)
    names = gateway.names
    trace = as_trace(source)
    from agentverify.temporal import Pattern

    if calls is not None and (not isinstance(calls, Pattern) or calls.kind != TOOL_CALL):
        raise TypeError("calls= takes a tool-call pattern from agentverify.temporal, such as call(decision=\"allowed\")")
    if calls is not None:
        # A condition on an attribute no tool call has (decision= on a cassette's run) would skip every call unseen.
        missing, tool_calls = object(), [e for e in trace if e.kind == TOOL_CALL]
        absent = [key for key in calls.conditions if tool_calls and all(e.get(key, missing) is missing for e in tool_calls)]
        if absent:
            raise ValueError(f"calls= asks for {', '.join(absent)}, which none of the trace's tool calls has, so nothing would be checked")
    violations: list[dict[str, Any]] = []
    last = 0
    for position, event in enumerate(trace):
        if event.kind != TOOL_CALL or (calls is not None and not calls.matches(event)):
            continue
        name = str(event.name)

        def deny(reason: str, rules: Sequence[int] = ()) -> None:
            violations.append({"position": position, "tool_name": name, "rules": [names[r] if r < len(names) else str(r) for r in rules], "reason": reason})

        action = gateway.actions.get(name)
        if action is None:
            deny("the action schema does not declare this tool")
            continue
        who = gateway.principal_of(event)
        if not who:
            deny("no principal for this call")
            continue
        # Epoch seconds, never going backwards (Dogwood rejects an out-of-order event); the position stands in when there is no time.
        last = timestamp = max(last, int(event.at.timestamp()) if event.at is not None else position)
        short = action.rsplit("::", 1)[-1].strip('"')
        declared = gateway.groups.get(short, set())
        arguments = dict(event.get("arguments") or {})
        context: dict[str, Any] = {}
        if "input" in declared:
            context["input"] = arguments
        if "system" in declared:
            context["system"] = {"now": _now(timestamp)}
        if context_for is not None:
            extra = dict(context_for(event, trace))
            if extra:
                if "session" not in declared:
                    raise ValueError(f"context_for gave context for {name}, but its action declares no 'session' context group")
                context["session"] = extra
        request = {"action": action, "kind": "request", "timestamp": timestamp, "principal": who, "resource": gateway.resource, "logged": {"input": arguments}, "context": context}
        try:
            decision = gateway.authorizer.is_authorized(request)
        except dogwood.DogwoodError as error:
            deny(f"Dogwood could not decide it ({type(error).__name__})")
            continue
        if decision is None:
            deny("Dogwood returned no decision")
            continue
        if not decision["allowed"]:  # a policy that fails to evaluate is skipped, as Cedar does; it matters only when nothing permits
            rules = decision["determining_rules"]
            deny("a forbid policy denies it" if rules else "Dogwood could not evaluate it" if decision["errors"] else "no policy permits it", rules)
            continue
        # An allowed call ran: record its outcome, with the result fields the action declares, so later temporal conditions see it.
        logged: dict[str, Any] = {"input": arguments}
        result, wanted = _json_value(event.get("result")), gateway.outputs.get(short, set())
        if isinstance(result, Mapping) and wanted:
            logged["output"] = {key: result[key] for key in wanted if key in result}
        # A call that failed is recorded as an error, as a gateway records it, so a formerly ...::response{} condition does not count it.
        outcome = "error" if event.get("error") is True else "response"
        response = {**request, "kind": outcome, "logged": logged, "context": {k: v for k, v in context.items() if k != "session"}}
        try:
            gateway.authorizer.is_authorized(response)
        except dogwood.DogwoodError as error:
            deny(f"Dogwood could not record its response ({type(error).__name__})")
    if violations:
        raise ToolAuthorizationError(violations)
