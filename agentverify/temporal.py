"""Temporal rules: rules about the order and timing of events in a trace.

What must come before, what must follow, within how long, how many times. ``assert_trajectory`` checks them against a trace: one recorded or live run of the agent system. This is runtime verification, a lightweight formal method: the rules have a precise meaning over a finite trace, and each check is deterministic, but it covers the runs you observe, not every possible run. Proving a property for every run is formal verification, which agentverify does not do.

::

    from agentverify import assert_trajectory
    from agentverify.temporal import after, before, call, event, never, once_per

    assert_trajectory(
        trace,
        before(event("confirmation", approved=True), call("door.lock"), same={"confirmationId": "confirmation_id"}, within=timedelta(minutes=10)),
        once_per(call("door.lock"), key="confirmation_id"),
        after(call("door.lock"), call("door.read_lock")),
        never(call("door.unlock")),
    )

A rule on a whole trace can say what must happen later (``after``, ``eventually``), which a policy checked at each call (a Dogwood ``when temporal`` condition) cannot. Provisional until 1.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Mapping, Optional, Sequence

from agentverify.events import TOOL_CALL, Event, Trace


@dataclass(frozen=True)
class Pattern:
    """Which events a rule is about: a kind, a name (``None``: any), and conditions on attributes (values or matchers such as ``ANY`` and ``MATCHES``; dotted keys reach inside, as ``"arguments.city"``)."""

    kind: str
    name: Optional[str] = None
    conditions: Mapping[str, Any] = field(default_factory=dict)

    def matches(self, event: Event) -> bool:
        if event.kind != self.kind or (self.name is not None and event.name != self.name):
            return False
        missing = object()
        for path, expected in self.conditions.items():
            actual = event.get(path, missing)
            if actual is missing or not expected == actual:
                return False
        return True

    def describe(self) -> str:
        """The kind, the name, and the conditions, which come from the rule, not the trace: ``call get_book_status(result.status='ACTIVE')``."""
        label = self.kind.replace("_", " ") if self.kind != TOOL_CALL else "call"
        label = f"{label} {self.name}" if self.name is not None else label
        return f"{label}({', '.join(f'{key}={value!r}' for key, value in self.conditions.items())})" if self.conditions else label


def call(name: Optional[str] = None, args: Optional[Mapping[str, Any]] = None, **attributes: Any) -> Pattern:
    """Tool calls of *name* (``None``: any tool), with argument conditions in *args* and attribute conditions (``decision="allowed"``) as keywords."""
    conditions = {f"arguments.{key}": value for key, value in (args or {}).items()}
    conditions.update(attributes)
    return Pattern(TOOL_CALL, name, conditions)


def event(kind: str, name: Optional[str] = None, **attributes: Any) -> Pattern:
    """Events of *kind* (and *name*, if given) whose attributes meet the keyword conditions (``approved=True``)."""
    return Pattern(kind, name, dict(attributes))


@dataclass(frozen=True)
class Violation:
    """Where a rule failed: the event's position (``None`` for the trace as a whole), what it was, and why (never a value)."""

    rule: str
    position: Optional[int]
    event: Optional[str]
    reason: str
    #: Which of the rules given to ``assert_trajectory`` (0-based), so rules with the same title stay apart.
    index: int = 0


class Rule:
    """A rule over a whole trace. ``check`` returns the violations."""

    label: Optional[str] = None

    def check(self, trace: Trace) -> list[Violation]:  # pragma: no cover — abstract
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover — abstract
        raise NotImplementedError

    @property
    def title(self) -> str:
        return self.label or self.describe()


def _correlated(first: Event, second: Event, same: Mapping[str, str]) -> bool:
    """Whether *first*'s attributes equal *second*'s, pairing ``same``'s keys (on *first*) with its values (on *second*)."""
    missing = object()
    for first_path, second_path in same.items():
        value = first.get(first_path, missing)
        if value is missing or value != second.get(second_path, missing):
            return False
    return True


def _close_enough(earlier: Event, later: Event, within: Optional[timedelta]) -> bool:
    if within is None:
        return True
    if earlier.at is None or later.at is None:
        raise ValueError("a rule with within= needs the time of each event it compares (the event's 'at')")
    return timedelta(0) <= later.at - earlier.at <= within


def _span(delta: timedelta) -> str:
    """``10m``, ``1h30m``, ``45s``: a window as rules are written."""
    seconds = int(delta.total_seconds())
    parts = [(seconds // 86400, "d"), (seconds % 86400 // 3600, "h"), (seconds % 3600 // 60, "m"), (seconds % 60, "s")]
    return "".join(f"{n}{unit}" for n, unit in parts if n) or "0s"


def _same_label(same: Mapping[str, str]) -> str:
    return ", ".join(key if key == value else f"{key}={value}" for key, value in same.items())


def _matching(same: Mapping[str, str], other_is_first: bool) -> str:
    """How the rule ties the two events together, from the side of the event that has no partner: ``whose arguments.book_id is this call's arguments.book``."""
    if not same:
        return ""
    pairs = [(first, then) for first, then in same.items()]
    if other_is_first:  # the missing event is the first one; this event is the "then"
        return " whose " + " and ".join(f"{first} is this one's {then}" for first, then in pairs)
    return " whose " + " and ".join(f"{then} is this one's {first}" for first, then in pairs)


@dataclass(frozen=True)
class _Before(Rule):
    first: Pattern
    then: Pattern
    same: Mapping[str, str]
    within: Optional[timedelta]
    label: Optional[str]

    def describe(self) -> str:
        extra = (f", same {_same_label(self.same)}" if self.same else "") + (f", within {_span(self.within)}" if self.within is not None else "")
        return f"before({self.first.describe()}, {self.then.describe()}{extra})"

    def check(self, trace: Trace) -> list[Violation]:
        violations = []
        for position, later in enumerate(trace):
            if not self.then.matches(later):
                continue
            if not any(self.first.matches(earlier) and _correlated(earlier, later, self.same) and _close_enough(earlier, later, self.within) for earlier in trace[:position]):
                violations.append(Violation(self.title, position, later.describe(), f"no earlier {self.first.describe()}" + _matching(self.same, True) + (f" within {_span(self.within)}" if self.within is not None else "")))
        return violations


@dataclass(frozen=True)
class _After(Rule):
    trigger: Pattern
    then: Pattern
    same: Mapping[str, str]
    within: Optional[timedelta]
    label: Optional[str]

    def describe(self) -> str:
        extra = (f", same {_same_label(self.same)}" if self.same else "") + (f", within {_span(self.within)}" if self.within is not None else "")
        return f"after({self.trigger.describe()}, {self.then.describe()}{extra})"

    def check(self, trace: Trace) -> list[Violation]:
        violations = []
        for position, earlier in enumerate(trace):
            if not self.trigger.matches(earlier):
                continue
            if not any(self.then.matches(later) and _correlated(earlier, later, self.same) and _close_enough(earlier, later, self.within) for later in trace[position + 1 :]):
                violations.append(Violation(self.title, position, earlier.describe(), f"no later {self.then.describe()}" + _matching(self.same, False) + (f" within {_span(self.within)}" if self.within is not None else "")))
        return violations


@dataclass(frozen=True)
class _Never(Rule):
    pattern: Pattern
    label: Optional[str]

    def describe(self) -> str:
        return f"never({self.pattern.describe()})"

    def check(self, trace: Trace) -> list[Violation]:
        return [Violation(self.title, position, e.describe(), "it happened") for position, e in enumerate(trace) if self.pattern.matches(e)]


@dataclass(frozen=True)
class _Eventually(Rule):
    pattern: Pattern
    label: Optional[str]

    def describe(self) -> str:
        return f"eventually({self.pattern.describe()})"

    def check(self, trace: Trace) -> list[Violation]:
        return [] if any(self.pattern.matches(e) for e in trace) else [Violation(self.title, None, None, f"no {self.pattern.describe()} in the trace")]


@dataclass(frozen=True)
class _OncePer(Rule):
    pattern: Pattern
    key: str
    label: Optional[str]

    def describe(self) -> str:
        return f"once_per({self.pattern.describe()}, {self.key})"

    def check(self, trace: Trace) -> list[Violation]:
        violations, seen, missing = [], [], object()
        for position, e in enumerate(trace):
            if not self.pattern.matches(e):
                continue
            value = e.get(self.key, missing)
            if value is missing:
                violations.append(Violation(self.title, position, e.describe(), f"it has no {self.key}"))
            elif value in seen:
                violations.append(Violation(self.title, position, e.describe(), f"a second one with the same {self.key}"))
            else:
                seen.append(value)
        return violations


def before(first: Pattern, then: Pattern, same: Optional[Mapping[str, str]] = None, within: Optional[timedelta] = None, name: Optional[str] = None) -> Rule:
    """Every *then* event has a *first* event earlier in the trace: with equal attributes where *same* pairs them (``{first's key: then's key}``), and no more than *within* before it."""
    return _Before(first, then, dict(same or {}), within, name)


def after(trigger: Pattern, then: Pattern, same: Optional[Mapping[str, str]] = None, within: Optional[timedelta] = None, name: Optional[str] = None) -> Rule:
    """Every *trigger* event is followed later in the trace by a *then* event: with equal attributes where *same* pairs them (``{trigger's key: then's key}``), and no more than *within* after it."""
    return _After(trigger, then, dict(same or {}), within, name)


def never(pattern: Pattern, name: Optional[str] = None) -> Rule:
    """No event in the trace matches *pattern*."""
    return _Never(pattern, name)


def eventually(pattern: Pattern, name: Optional[str] = None) -> Rule:
    """Some event in the trace matches *pattern*."""
    return _Eventually(pattern, name)


def once_per(pattern: Pattern, key: str, name: Optional[str] = None) -> Rule:
    """At most one *pattern* event for each value of the attribute *key* (one action per approval); an event without *key* is a violation."""
    return _OncePer(pattern, key, name)


def check(trace: Trace, rules: Sequence[Rule]) -> list[Violation]:
    from dataclasses import replace

    return [replace(violation, index=index) for index, rule in enumerate(rules) for violation in rule.check(trace)]
