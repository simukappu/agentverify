# Runtime Verification of Agent Traces

The details behind [Runtime Verification](../README.md#runtime-verification) in the README.

Some rules are about a whole run, not a single call: a lock only after the owner approved it, within ten minutes, once per approval, and read back afterwards; never an unlock at all. agentverify checks such rules against a **trace**, what the agent system did, in order. This is **runtime verification**: a lightweight formal method that checks one or a few observed runs against a precise specification. Each check is deterministic, so it runs in CI on recorded runs, and it also runs on live runs and their samples.

| | What it shows | agentverify |
|---|---|---|
| Testing | Chosen inputs give the expected results | the assertions on an `ExecutionResult` |
| Runtime verification | Observed runs keep a formal specification | `assert_trajectory`, `assert_tool_calls_authorized` |
| Formal verification | Every possible run keeps the specification (a proof) | not in scope |

A trace that keeps the rules says nothing about the runs that were not observed. How much the observed runs cover is what [live runs](live-runs.md) measure, and a run's rules are only as good as the trace: they can check an approval only if the trace records it.

For a complete example on an official sample agent, see [`examples/strands-library-book-renewal`](../examples/strands-library-book-renewal): the Strands Library Book Renewal Agent's requirements as temporal rules and its own Cedar policy, on recorded runs.

## Traces

A `Trace` is a list of `Event`s: a `kind`, a `name`, when it happened (`at`, if known), and attributes.

- From an `ExecutionResult` (a cassette, a framework adapter, `from_otel`): `Trace.from_result(result)`, or pass the result straight to the assertions. `Trace.from_result(result, outputs=True)` also makes each model step's text a `model_output` event (with `text`, `step`, `agent`, and `tool_calls`, the number of tool calls the step made), before that step's tool calls, so a rule can see a tool called after the model already answered: `never_after(event("model_output", tool_calls=0), call())` (a step that calls tools may start with "Let me look."). Passing the result itself to the assertions leaves these events out. Each handoff becomes a `handoff` event (named after the agent handed to, with `from_agent`), after the tool calls of the step that handed off, or before the first step of the next agent when it happened between steps; each tool call a `tool_call` event (with `arguments`, `result`, `error`, `call_id`, `step`, and `agent`), and the final output a `final_output` event (with `text`). A tool call has the time it started when the cassette recorded one (`ToolCall.at`, from 0.14.0); the other events, and calls from a framework adapter or an older cassette, have no time.
- From a log of your own, such as a tool gateway's records together with the approvals a person gave outside the model's conversation: `from_events(path)` reads JSON Lines, one event per line, and `from_events([...])` takes the dicts.

```json
{"kind": "tool_call", "name": "door.lock", "at": "2026-12-09T10:00:00Z", "decision": "needs_confirmation", "call_id": "A"}
{"kind": "confirmation", "at": "2026-12-09T10:03:00Z", "confirmationId": "c1", "approved": true, "approver": "author"}
{"kind": "tool_call", "name": "door.lock", "at": "2026-12-09T10:04:00Z", "decision": "allowed", "confirmation_id": "c1", "arguments": {}}
{"kind": "tool_call", "name": "door.read_lock", "at": "2026-12-09T10:04:05Z", "decision": "allowed"}
```

`kind` is required. `at` is ISO 8601 text (`Z`, `+09:00`, or `+0900`; without one it is UTC; any number of fraction digits) or epoch seconds. Every other key is an attribute; a tool call's arguments go in `arguments`.

## Temporal Rules

`assert_trajectory(trace, *rules, tag=None)` checks rules from `agentverify.temporal` against a trace and raises `TemporalRuleError` with every violation: the rule, the event's position, and the reason. The rule's own conditions are shown; a value from the trace never is. `check_trajectory(trace, *rules)` returns the same violations as a list instead of raising, for counting them, as in a daily check of production records: each `Violation` has `rule` (the title), `rule_name` (the `name=` it was given, or `None`), `index`, `position`, `event`, and `reason`. `rule_coverage(trace, *rules)` says how much each rule looked at: a `RuleCoverage` per rule with how many events each of its patterns matched (`counts`, such as `{"first": 2, "then": 0}`), and `vacuous`, true when the pattern the rule checks matched none, so the rule passed without checking anything (see below).

```python
from datetime import timedelta
from agentverify import assert_trajectory, from_events
from agentverify.temporal import after, before, call, event, never, once_per

assert_trajectory(
    from_events("gateway.jsonl"),
    before(event("confirmation", approved=True, approver="author"), call("door.lock", decision="allowed"),
           same={"confirmationId": "confirmation_id"}, within=timedelta(minutes=10)),
    once_per(call("door.lock", decision="allowed"), key="confirmation_id"),
    after(call("door.lock", decision="allowed"), call("door.read_lock"), name="read back after a lock"),
    never(call("door.unlock")),
)
```

| Pattern | Matches |
|---|---|
| `call(name=None, args=None, where=None, **attributes)` | `tool_call` events of the tool `name` (any tool for `None`; a matcher such as `ONE_OF` or `NONE_OF` too), with argument conditions in `args`, conditions on dotted paths in `where`, and attribute conditions as keywords |
| `event(kind, name=None, where=None, **attributes)` | events of `kind` (and `name`, a value or a matcher), with conditions in `where` and as keywords |

Conditions are values or matchers, and dotted keys reach inside an attribute (`"arguments.city"`), into a list with `[n]` (`"result.items[0].status"`, `[-1]` for the last), and through JSON text too (`"result.status"` on a tool result recorded as text). A key with a dot cannot be a keyword, so `where=` takes the same conditions as a dict: `call("get_presence", where={"result.status": "known"})`; the keyword and `where=` forms mean the same (an attribute named `where` goes in `where={"where": ...}`). A key that itself holds brackets (`tags[]`) is read as it is. A path that cannot be read (`a..b`, `[*]`) is a `ValueError` when the rule is written. A condition needs the attribute, and a name matcher needs a name: an event without it does not match, whatever the matcher.

| Matcher | Matches |
|---|---|
| `ANY`, `MATCHES(regex)` | anything; text the regex finds a match in |
| `LT(x)`, `LE(x)`, `GT(x)`, `GE(x)`, `BETWEEN(low, high)` | a number, or a time (a `datetime`, or extended ISO 8601 text such as `2026-12-10T10:00:00Z`; a digit-only id is never a time), compared with the bounds (`BETWEEN` includes both). A number never matches a time bound, nor the other way |
| `ONE_OF(*values)`, `NONE_OF(*values)` | a value equal to one of the values (which may be matchers), or to none of them |
| `AGE_AT_MOST(timedelta)` (from `agentverify.temporal`) | a time no later than the event's own `at` and no more than that before it: `call("get_presence", **{"result.observed_at": AGE_AT_MOST(timedelta(minutes=15))})` reads a presence observed in the 15 minutes before the call. The event needs an `at`, or `ValueError`; anywhere else (a `ToolCall` argument, inside `ONE_OF`) it raises `TypeError` |

The comparisons and `ONE_OF` / `NONE_OF` also work in `ToolCall` arguments (`ToolCall("renew", {"days": BETWEEN(1, 30)})`). A value condition is how a rule notices a wrong value, such as a stale result, which no rule about order can.

| Rule | Holds when |
|---|---|
| `before(first, then, same=None, within=None)` | every `then` event has a `first` event earlier in the trace |
| `after(trigger, then, same=None, within=None)` | every `trigger` event is followed later by a `then` event |
| `never(pattern)` | no event matches |
| `eventually(pattern)` | some event matches |
| `once_per(pattern, key)` | at most one matching event for each value of the attribute `key`; one without `key` is a violation |
| `never_after(trigger, pattern, same=None, within=None)` | no `pattern` event comes after a `trigger` event (no tool call once the answer is out) |
| `never_between(open, close, pattern, same=None, within=None)` | no `pattern` event comes after an `open` event before the next `close` event, or the end of the trace when none comes (no lock between a confirmation's expiry and the next confirmation) |
| `exclusive(start, end, key, require_end=False)` | one at a time: `start` and `end` events pair up by the attribute `key`, and no `start` comes while another key's has not ended. A second start with the same key before its end, and a start without `key`, are violations; with `require_end=True`, so is a start whose end never comes |

- `same={first's key: then's key}` requires the two events' attributes to be equal (the same confirmation id, the same arguments). In `never_between`, it ties `open` to both `close` and `pattern`: only the same door's confirmation closes that door's window.
- `within=timedelta(...)` requires the second event no later than that after the first; both events need an `at`, or `ValueError`.
- A rule with no event to check passes: `before(call("store_presence_now"), event("final_output"))` holds on a trace with no final output at all. To make sure the rule had something to check, add `eventually(event("final_output"))`, count with `trace.matching(pattern)` (`len(trace.matching(event("final_output"))) == 1`), or list the rules that checked nothing: `[c.rule for c in rule_coverage(trace, *RULES) if c.vacuous]`.
- Rules read a trace as complete: a trace cut before a deadline fails `after(..., within=...)`, as one cut before the event `eventually` or `exclusive(require_end=True)` waits for does; a pending result is planned for 1.1 ([#20](https://github.com/simukappu/agentverify/issues/20)).
- `name=` names a rule in the failure message; otherwise the title shows the patterns with their conditions (`call pay(decision='denied')`).
- A rule over the whole trace can say what must happen later (`after`, `eventually`), which a policy decided at each call cannot.

## Checking Tool Calls Against Dogwood Policies

`assert_tool_calls_authorized(trace, policies, action_schema)` checks each tool call in a trace against the policies a tool gateway enforces at run time, so the same policy file serves the gateway and the tests. It needs `pip install "agentverify[dogwood]"`.

The policies are [Dogwood](https://github.com/dogwood-policy/dogwood), the open-source policy language for agents and their tools: [Cedar](https://cedarpolicy.com/) policies, which it evaluates as they are, plus `when temporal { ... }` conditions over the calls before each one. Strands Agents' `DogwoodAuthorization` handler and Amazon Bedrock AgentCore Policy enforce Dogwood at run time.

```python
from agentverify import assert_tool_calls_authorized
from agentverify.temporal import call

assert_tool_calls_authorized(
    "gateway.jsonl",
    calls=call(decision="allowed"),        # the calls the gateway ran, not the ones it held back
    policies="policies/home.dw",          # or plain Cedar, .cedar
    action_schema="policies/home.cedarschema",
    principal=lambda event: {"type": "Home::User", "id": event.get("caller")},
    context_for=lambda event, trace: {"approved": approval_for(event, trace)},
)
```

```text
// policies/home.dw
@id("lock_after_confirmation")
permit (principal, action == Home::Action::"door_lock", resource)
when temporal { formerly within 10m Home::Action::"ask_confirmation"::response{ input.door: context.input.door } };
```

- Each `tool_call` event (or each one matching `calls=`, a pattern from `agentverify.temporal`) is decided by Dogwood (the `dogwood-aws` package) in trace order, as a `request` with its arguments in `context.input` and, when the action declares it, its time in `context.system.now`. An allowed call's outcome is recorded too, as a gateway records it: an `error` when the call failed (its `error` attribute is `true`), else a `response` with the fields of its `result` that the action's `output` declares, so a later `formerly ... ::response{ output.approved: true }` condition can see it. Other events are not decided.
- A policy that fails to evaluate is skipped, as in Cedar: a call another policy permits stays allowed.
- Instead of `action_schema`, `tools=` takes the tools as MCP describes them (`name`, `description`, `inputSchema`), and Dogwood generates the schema (namespace `Drupe`, resource `Gateway`). As in Strands' handler, `input` is optional there for a tool with no required argument: Dogwood drops an empty record from a request, so a call with no arguments has no `input`. In an `action_schema` of your own, declare such a tool's `input` with `input?:`.
- `principal` is an entity or a function of the event (default: `User::"anonymous"` in the schema's namespace); `resource` defaults to the schema's `Resource` (or `Gateway`) `"agent"`.
- `context_for(event, trace)` adds fields read as `context.session.<field>`, for facts outside the call such as an approval; the action must declare a `session` context group.
- An event with no `at` takes its position in the trace as its time, so time windows mean little there.
- `ToolAuthorizationError` lists each denied call: its position, the tool, the `@id` (or position) of the policies that decided it, and why. A tool the schema does not declare, a call with no principal, a call Dogwood cannot decide, and a response it will not record are denials too (fail-closed).

**Which one.** Write a rule the gateway also enforces in Dogwood, and check the same file here. Write a rule only a whole trace can show (a read-back after a lock, no unlock anywhere in the run) as a temporal rule. Dogwood looks only at what came before each call, and its temporal conditions become context fields when lowered to Cedar, so Cedar's policy analysis does not reason about them.

## Measuring a Formal Checker

A rule-based or formal checker can still miss. To measure how often, give it to [`calibrate_judge`](faults.md#calibrating-a-judge) as the judge, on pairs of runs with a known fault:

```python
from agentverify import JudgePair, calibrate_judge, assert_trajectory, TemporalRuleError

def rules_flag(trace):
    try:
        assert_trajectory(trace, *HOME_RULES)
        return False
    except TemporalRuleError:
        return True

report = calibrate_judge([JudgePair(original=run, mutated=broken, kind="stale-approval") for run, broken in pairs], rules_flag)
```

The faults come from [`mutate_cassette`](faults.md) or a mutated log. Recall below 1 says which kinds of fault the rules do not describe.

## Related Work

Checked on 2026-12-09. agentverify borrows the idea, not the code, unless noted.

- Runtime verification as a field: the [Runtime Verification conference](https://runtime-verification.github.io/) ("lightweight formal methods applied during the execution of programs").
- Dogwood: M. Brooker, J. Tassarotti, J.-B. Tristan, [Introducing Dogwood: runtime verification for AI agents](https://aws.amazon.com/blogs/opensource/introducing-dogwood-runtime-verification-for-ai-agents/), AWS Open Source Blog, 2026-08-06; [dogwood-policy/dogwood](https://github.com/dogwood-policy/dogwood) (a bounded, past-only fragment of metric first-order temporal logic; a Lean 4 specification). agentverify calls it through `dogwood-aws`.
- Cedar: [Cedar: A New Language for Expressive, Fast, Safe, and Analyzable Authorization](https://arxiv.org/abs/2403.04651) and [How We Built Cedar: A Verification-Guided Approach](https://arxiv.org/abs/2407.01688).
- Temporal rules over LLM agent traces: ContrAgent, LTLf assume-guarantee contracts for online gating and offline trace evaluation ([arXiv:2609.18128](https://arxiv.org/abs/2609.18128)); AgentLTL, a first-order LTL language scoring completed traces ([arXiv:2607.02599](https://arxiv.org/abs/2607.02599)); AgentSpec, a runtime-enforcement DSL ([arXiv:2503.18666](https://arxiv.org/abs/2503.18666)).
- Offline monitoring of recorded agent runs with MFOTL and MonPoly, which finds that temporal monitoring helps exactly when the trace records approvals and times ([arXiv:2610.09793](https://arxiv.org/abs/2610.09793)).
- Limits: the recall of a fixed set of LTL monitors is bounded by how concentrated the attacks are ([arXiv:2608.01388](https://arxiv.org/abs/2608.01388)); runtime enforcement can carry a wrong policy across the trust boundary ([arXiv:2612.01151](https://arxiv.org/abs/2612.01151)).
