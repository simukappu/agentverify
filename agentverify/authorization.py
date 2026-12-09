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
from agentverify.events import TOOL_CALL, Event, Trace

EntityRef = Mapping[str, str]
_RULE = re.compile(r'(?:@id\(\s*"((?:[^"\\]|\\.)*)"\s*\)\s*(?:@\w+\([^)]*\)\s*)*)?\b(permit|forbid)\s*\(')
_COMMENT = re.compile(r"//[^\n]*")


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


def _rule_names(policies: str) -> list[str]:
    """Each policy's ``@id``, in order, or its position when it has none; Dogwood names the deciding rules by position."""
    return [identifier or str(position) for position, (identifier, _) in enumerate(_RULE.findall(_COMMENT.sub("", policies)))]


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
        lowered = json.loads(dogwood.lower(policies, action_schema)["cedar_schema_json"])
        self.groups: dict[str, set[str]] = {}
        entity_types: set[str] = set()
        self.prefix = ""
        for namespace, declaration in lowered.items():
            prefix = f"{namespace}::" if namespace else ""
            entity_types.update(prefix + name for name in declaration.get("entityTypes", {}))
            for action, spec in declaration.get("actions", {}).items():
                self.groups[action] = set(spec.get("appliesTo", {}).get("context", {}).get("attributes", {}))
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
    schema = _source(action_schema, (".cedarschema",)) if action_schema is not None else dogwood.mcp_to_cedar_schema([dict(t) for t in tools or []])
    gateway = _Gateway(policy_text, schema, principal, resource)
    names = _rule_names(policy_text)
    trace = as_trace(source)
    violations: list[dict[str, Any]] = []
    last = 0
    for position, event in enumerate(trace):
        if event.kind != TOOL_CALL:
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
        declared = gateway.groups.get(action.rsplit("::", 1)[-1].strip('"'), set())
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
        elif decision["errors"]:
            deny("Dogwood could not evaluate it", decision["determining_rules"])
        elif not decision["allowed"]:
            rules = decision["determining_rules"]
            deny("a forbid policy denies it" if rules else "no policy permits it", rules)
        else:  # an allowed call ran: later temporal conditions can see its response
            gateway.authorizer.is_authorized({**request, "kind": "response", "context": {k: v for k, v in context.items() if k != "session"}})
    if violations:
        raise ToolAuthorizationError(violations)
