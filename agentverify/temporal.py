"""Temporal rules: rules about the order and timing of events in a trace.

What must come before, what must follow, what must not follow, within how long, how many times, one at a time. ``assert_trajectory`` checks them against a trace: one recorded or live run of the agent system. This is runtime verification, a lightweight formal method: the rules have a precise meaning over a finite trace, and each check is deterministic, but it covers the runs you observe, not every possible run. Proving a property for every run is formal verification, which agentverify does not do.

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
    #: The event's name, or a matcher for it (``MATCHES``, ``ONE_OF``, ``NONE_OF``); ``None``: any.
    name: Any = None
    conditions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from agentverify.events import _check_path

        for path in self.conditions:
            _check_path(path)  # a path Event.get cannot read fails when the rule is written, not when an event reaches it

    def matches(self, event: Event) -> bool:
        if event.kind != self.kind or (self.name is not None and (event.name is None or not self.name == event.name)):
            return False
        missing = object()
        for path, expected in self.conditions.items():
            actual = event.get(path, missing)
            if actual is missing:
                return False
            if isinstance(expected, AGE_AT_MOST):
                if not expected.holds(actual, event):
                    return False
            elif not expected == actual:
                return False
        return True

    def describe(self) -> str:
        """The kind, the name, and the conditions, which come from the rule, not the trace: ``call get_book_status(result.status='ACTIVE')``."""
        label = self.kind.replace("_", " ") if self.kind != TOOL_CALL else "call"
        label = label if self.name is None else f"{label} {self.name}" if isinstance(self.name, str) else f"{label} {self.name!r}"
        return f"{label}({', '.join(f'{key}={value!r}' for key, value in self.conditions.items())})" if self.conditions else label


class AGE_AT_MOST:
    """A condition on an attribute holding a time: no later than the event's own ``at``, and no more than *age* before it. ``call("get_presence", **{"result.observed_at": AGE_AT_MOST(timedelta(minutes=15))})``: the presence the call read was observed in the 15 minutes before the call.

    The attribute is ISO 8601 text, epoch seconds, or a ``datetime``. A value that is not a time does not match; an event with no ``at`` is a ``ValueError``. Only for ``call()`` and ``event()`` conditions, since it needs the event.
    """

    __slots__ = ("age",)

    def __init__(self, age: timedelta) -> None:
        if not isinstance(age, timedelta) or age < timedelta(0):
            raise ValueError(f"AGE_AT_MOST takes a timedelta of zero or more, got {age!r}")
        self.age = age

    def holds(self, value: Any, event: Event) -> bool:
        from agentverify.events import _value_time

        if event.at is None:
            raise ValueError("AGE_AT_MOST needs the time of the event it is checked on (the event's 'at')")
        moment = _value_time(value)
        return moment is not None and timedelta(0) <= event.at - moment <= self.age

    def __eq__(self, other: Any) -> bool:
        raise TypeError("AGE_AT_MOST needs the event, so it works only as a condition of call() or event(), not in ToolCall arguments or inside another matcher")

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"AGE_AT_MOST({_span(self.age)})"


def call(name: Any = None, args: Optional[Mapping[str, Any]] = None, where: Optional[Mapping[str, Any]] = None, **attributes: Any) -> Pattern:
    """Tool calls of *name* (a matcher such as ``ONE_OF`` or ``NONE_OF`` too; ``None``: any tool), with argument conditions in *args*, conditions on dotted paths in *where* (``where={"result.status": "known"}``), and attribute conditions (``decision="allowed"``) as keywords."""
    conditions = {f"arguments.{key}": value for key, value in (args or {}).items()}
    more = _where(where, attributes)
    both = set(conditions) & set(more)
    if both:
        raise ValueError(f"a condition on {', '.join(sorted(both))} is given both in args= and in where= or a keyword")
    return Pattern(TOOL_CALL, name, {**conditions, **more})


def _where(where: Optional[Mapping[str, Any]], attributes: Mapping[str, Any]) -> dict[str, Any]:
    if where is not None and not isinstance(where, Mapping):
        raise TypeError(f"where= takes the conditions on dotted paths as a dict, got {type(where).__name__}; for an attribute named 'where', write where={{'where': ...}}")
    both = set(where or {}) & set(attributes)
    if both:
        raise ValueError(f"a condition on {', '.join(sorted(both))} is given both in where= and as a keyword")
    return {**dict(where or {}), **attributes}


def event(kind: str, name: Any = None, where: Optional[Mapping[str, Any]] = None, **attributes: Any) -> Pattern:
    """Events of *kind* (and *name*, if given) whose attributes meet the conditions: on dotted paths in *where* (``where={"result.observed_at": AGE_AT_MOST(...)}``), and as keywords (``approved=True``)."""
    return Pattern(kind, name, _where(where, attributes))


@dataclass(frozen=True)
class Violation:
    """Where a rule failed: the event's position (``None`` for the trace as a whole), what it was, and why (never a value)."""

    rule: str
    position: Optional[int]
    event: Optional[str]
    reason: str
    #: Which of the rules given to ``assert_trajectory`` (0-based), so rules with the same title stay apart.
    index: int = 0
    #: The ``name=`` the rule was given, or ``None``.
    rule_name: Optional[str] = None


class Rule:
    """A rule over a whole trace, as ``before()``, ``after()``, and the other rule functions return it. ``check`` returns the violations.

    Public as a type, for annotations (``RULES: list[Rule]``); writing your own subclass is not supported.
    """

    label: Optional[str] = None
    #: Which of ``patterns()`` the rule checks: when it matches nothing, the rule passes without checking anything. ``None`` for ``never`` and ``eventually``, which hold or fail on the whole trace.
    subject: Optional[str] = None

    def check(self, trace: Trace) -> list[Violation]:  # pragma: no cover — abstract
        raise NotImplementedError

    def patterns(self) -> dict[str, Pattern]:  # pragma: no cover — abstract
        """The rule's patterns by their role (``"first"``, ``"then"``, ...), in the order the rule takes them."""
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
    subject = "then"

    def patterns(self) -> dict[str, Pattern]:
        return {"first": self.first, "then": self.then}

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
    subject = "trigger"

    def patterns(self) -> dict[str, Pattern]:
        return {"trigger": self.trigger, "then": self.then}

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

    def patterns(self) -> dict[str, Pattern]:
        return {"pattern": self.pattern}

    def describe(self) -> str:
        return f"never({self.pattern.describe()})"

    def check(self, trace: Trace) -> list[Violation]:
        return [Violation(self.title, position, e.describe(), "it happened") for position, e in enumerate(trace) if self.pattern.matches(e)]


@dataclass(frozen=True)
class _Eventually(Rule):
    pattern: Pattern
    label: Optional[str]

    def patterns(self) -> dict[str, Pattern]:
        return {"pattern": self.pattern}

    def describe(self) -> str:
        return f"eventually({self.pattern.describe()})"

    def check(self, trace: Trace) -> list[Violation]:
        return [] if any(self.pattern.matches(e) for e in trace) else [Violation(self.title, None, None, f"no {self.pattern.describe()} in the trace")]


@dataclass(frozen=True)
class _OncePer(Rule):
    pattern: Pattern
    key: str
    label: Optional[str]
    subject = "pattern"

    def patterns(self) -> dict[str, Pattern]:
        return {"pattern": self.pattern}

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


@dataclass(frozen=True)
class _NeverAfter(Rule):
    trigger: Pattern
    pattern: Pattern
    until: Optional[Pattern]
    same: Mapping[str, str]
    within: Optional[timedelta]
    label: Optional[str]

    @property
    def subject(self) -> str:  # type: ignore[override]
        return "trigger" if self.until is None else "open"

    def patterns(self) -> dict[str, Pattern]:
        if self.until is None:
            return {"trigger": self.trigger, "pattern": self.pattern}
        return {"open": self.trigger, "close": self.until, "pattern": self.pattern}

    def describe(self) -> str:
        extra = (f", same {_same_label(self.same)}" if self.same else "") + (f", within {_span(self.within)}" if self.within is not None else "")
        if self.until is None:
            return f"never_after({self.trigger.describe()}, {self.pattern.describe()}{extra})"
        return f"never_between({self.trigger.describe()}, {self.until.describe()}, {self.pattern.describe()}{extra})"

    def check(self, trace: Trace) -> list[Violation]:
        flagged: dict[int, int] = {}  # the event that broke the rule -> the trigger it came after (the first one)
        for opened, trigger in enumerate(trace):
            if not self.trigger.matches(trigger):
                continue
            for position in range(opened + 1, len(trace)):
                later = trace[position]
                if self.until is not None and self.until.matches(later) and _correlated(trigger, later, self.same):
                    break
                if self.within is not None and trigger.at is not None and later.at is not None and later.at - trigger.at > self.within:
                    break  # in trace order, the window has passed
                if self.pattern.matches(later) and _correlated(trigger, later, self.same) and _close_enough(trigger, later, self.within):
                    flagged.setdefault(position, opened)
            if self.until is None and self.within is None and not self.same:
                break  # the first trigger's window already covers everything after it
        window = (f" within {_span(self.within)}" if self.within is not None else "") + ("" if self.until is None else f", with no {self.until.describe()} in between")
        return [
            Violation(self.title, position, trace[position].describe(), f"it came after {self.trigger.describe()} #{opened}" + _matching(self.same, True) + window)
            for position, opened in sorted(flagged.items())
        ]


@dataclass(frozen=True)
class _Exclusive(Rule):
    start: Pattern
    end: Pattern
    key: str
    require_end: bool
    label: Optional[str]
    subject = "start"

    def patterns(self) -> dict[str, Pattern]:
        return {"start": self.start, "end": self.end}

    def describe(self) -> str:
        return f"exclusive({self.start.describe()}, {self.end.describe()}, {self.key}" + (", require_end" if self.require_end else "") + ")"

    def check(self, trace: Trace) -> list[Violation]:
        violations: list[Violation] = []
        missing = object()
        open_: list[tuple[Any, int]] = []  # (key value, position of its start), in the order they started
        for position, e in enumerate(trace):
            ends = self.end.matches(e)
            if ends and self.start.matches(e):
                # One that matches both patterns ends its key's run when one is open, and starts one otherwise.
                ends = any(other == e.get(self.key, missing) for other, _ in open_)
            if not ends and self.start.matches(e):
                value = e.get(self.key, missing)
                if value is missing:
                    violations.append(Violation(self.title, position, e.describe(), f"it has no {self.key}"))
                    continue
                if any(other == value for other, _ in open_):
                    violations.append(Violation(self.title, position, e.describe(), f"it starts again before the {self.end.describe()} with the same {self.key}"))
                    continue
                if open_:
                    violations.append(Violation(self.title, position, e.describe(), f"it starts while #{open_[-1][1]} with another {self.key} has not ended"))
                open_.append((value, position))
            elif ends:
                value = e.get(self.key, missing)
                open_ = [(other, at) for other, at in open_ if value is missing or other != value]
        if self.require_end:
            violations.extend(Violation(self.title, at, trace[at].describe(), f"no {self.end.describe()} with the same {self.key} before the trace ends") for _, at in open_)
        return sorted(violations, key=lambda v: v.position or 0)


def _same(same: Optional[Mapping[str, str]]) -> dict[str, str]:
    from agentverify.events import _check_path

    return {_check_path(first): _check_path(then) for first, then in (same or {}).items()}


def _key(key: str) -> str:
    from agentverify.events import _check_path

    return _check_path(key)


def before(first: Pattern, then: Pattern, same: Optional[Mapping[str, str]] = None, within: Optional[timedelta] = None, name: Optional[str] = None) -> Rule:
    """Every *then* event has a *first* event earlier in the trace: with equal attributes where *same* pairs them (``{first's key: then's key}``), and no more than *within* before it."""
    return _Before(first, then, _same(same), within, name)


def after(trigger: Pattern, then: Pattern, same: Optional[Mapping[str, str]] = None, within: Optional[timedelta] = None, name: Optional[str] = None) -> Rule:
    """Every *trigger* event is followed later in the trace by a *then* event: with equal attributes where *same* pairs them (``{trigger's key: then's key}``), and no more than *within* after it."""
    return _After(trigger, then, _same(same), within, name)


def never(pattern: Pattern, name: Optional[str] = None) -> Rule:
    """No event in the trace matches *pattern*."""
    return _Never(pattern, name)


def eventually(pattern: Pattern, name: Optional[str] = None) -> Rule:
    """Some event in the trace matches *pattern*."""
    return _Eventually(pattern, name)


def once_per(pattern: Pattern, key: str, name: Optional[str] = None) -> Rule:
    """At most one *pattern* event for each value of the attribute *key* (one action per approval); an event without *key* is a violation."""
    return _OncePer(pattern, _key(key), name)


def never_after(trigger: Pattern, pattern: Pattern, same: Optional[Mapping[str, str]] = None, within: Optional[timedelta] = None, name: Optional[str] = None) -> Rule:
    """No *pattern* event comes after a *trigger* event: with equal attributes where *same* pairs them (``{trigger's key: pattern's key}``), and, with *within*, only in that long after it. ``never_after(event("answer_sent"), call())``: no tool call once the answer is out."""
    return _NeverAfter(trigger, pattern, None, _same(same), within, name)


def never_between(open: Pattern, close: Pattern, pattern: Pattern, same: Optional[Mapping[str, str]] = None, within: Optional[timedelta] = None, name: Optional[str] = None) -> Rule:
    """No *pattern* event comes after an *open* event and before the next *close* event (or the end of the trace, when none comes): no lock between a confirmation's expiry and the next confirmation. *same* pairs *open*'s attributes with both *close*'s and *pattern*'s; *within* limits the window to that long after *open*."""
    return _NeverAfter(open, pattern, close, _same(same), within, name)


def exclusive(start: Pattern, end: Pattern, key: str, require_end: bool = False, name: Optional[str] = None) -> Rule:
    """One at a time: *start* and *end* events pair up by the attribute *key* (a run's id), and no *start* comes while another key's start has not ended. A second start with the same key before its end, and a start without *key*, are violations too; with *require_end*, so is a start whose end never comes."""
    return _Exclusive(start, end, _key(key), require_end, name)


@dataclass(frozen=True)
class RuleCoverage:
    """How much of a trace a rule looked at: how many events each of its patterns matched (``counts``, by role), and whether the pattern it checks matched none (``vacuous``: the rule passed without checking anything)."""

    rule: str
    rule_name: Optional[str]
    index: int
    counts: Mapping[str, int]
    vacuous: bool


def coverage(trace: Trace, rules: Sequence[Rule]) -> list[RuleCoverage]:
    result = []
    for index, rule in enumerate(rules):
        patterns = rule.patterns()
        counts = {role: sum(1 for e in trace if pattern.matches(e)) for role, pattern in patterns.items()}
        result.append(RuleCoverage(rule.title, rule.label, index, counts, rule.subject is not None and counts[rule.subject] == 0))
    return result


def check(trace: Trace, rules: Sequence[Rule]) -> list[Violation]:
    from dataclasses import replace

    return [replace(violation, index=index, rule_name=rule.label) for index, rule in enumerate(rules) for violation in rule.check(trace)]
