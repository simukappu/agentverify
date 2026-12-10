"""Matchers for flexible tool call argument verification.

Provides ANY (wildcard matcher), MATCHES (regex matcher), the comparisons LT, LE, GT, GE, and BETWEEN (numbers and times), ONE_OF and NONE_OF, and OrderMode (sequence comparison modes) for use with the assertion engine. The comparisons and ONE_OF / NONE_OF are provisional until 1.1.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Pattern, Union


class _ANYType:
    """Singleton matcher that equals any value.

    Used as a wildcard in expected ToolCall arguments so that specific argument values can be ignored during assertion.
    """

    _instance: _ANYType | None = None

    def __new__(cls) -> _ANYType:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __eq__(self, other: Any) -> bool:
        return True

    def __ne__(self, other: Any) -> bool:
        return False

    def __hash__(self) -> int:
        return 0

    def __repr__(self) -> str:
        return "ANY"


ANY = _ANYType()


class MATCHES:
    """Regex matcher for string argument values.

    Equal to any string where ``re.search(pattern, value)`` finds a match. Non-string values never match.

    Use as a wildcard in expected ToolCall arguments::

        from agentverify import ToolCall, MATCHES
        ToolCall("http_request", {"url": MATCHES(r"/points/")})

    Args:
        pattern: A regex pattern string or a pre-compiled ``re.Pattern``.
    """

    __slots__ = ("_pattern",)

    def __init__(self, pattern: Union[str, Pattern[str]]) -> None:
        if isinstance(pattern, re.Pattern):
            self._pattern = pattern
        else:
            self._pattern = re.compile(pattern)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, str):
            return False
        return self._pattern.search(other) is not None

    def __ne__(self, other: Any) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:  # pragma: no cover — defensive
        # Not truly hashable semantically (MATCHES(".*") == MATCHES(".*") is
        # undefined), but dict/set usage shouldn't crash.
        return hash(self._pattern.pattern)

    def __repr__(self) -> str:
        return f"MATCHES({self._pattern.pattern!r})"


class OrderMode(Enum):
    """Comparison mode for assert_tool_calls."""

    EXACT = "exact"  # Same tools, same order, same count
    IN_ORDER = "in_order"  # Subsequence match (other calls in between are OK)
    ANY_ORDER = "any_order"  # Set membership only (order doesn't matter)


def _orderable(value: Any) -> Any:
    """A number or a time (a ``datetime``, or extended ISO 8601 text) to compare, or ``None`` when *value* is neither."""
    from datetime import datetime

    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (datetime, str)):
        from agentverify.events import _value_time

        return _value_time(value)
    return None


class _Comparison:
    """Equal to a number or a time that compares with the bound as the subclass says. Anything else, or a number against a time, never matches."""

    __slots__ = ("_bounds", "_keys")
    _symbol = ""

    def __init__(self, *bounds: Any) -> None:
        keys = [_orderable(bound) for bound in bounds]
        if any(key is None for key in keys):
            raise ValueError(f"{type(self).__name__} compares numbers or times (a datetime, or ISO 8601 text), got {', '.join(repr(b) for b in bounds)}")
        if len({isinstance(key, (int, float)) for key in keys}) > 1:
            raise ValueError(f"{type(self).__name__} needs bounds of one kind, numbers or times")
        self._bounds, self._keys = bounds, keys

    def _holds(self, actual: Any) -> bool:  # pragma: no cover — abstract
        raise NotImplementedError

    def __eq__(self, other: Any) -> bool:
        actual = _orderable(other)
        if actual is None or isinstance(actual, (int, float)) != isinstance(self._keys[0], (int, float)):
            return False
        return self._holds(actual)

    def __ne__(self, other: Any) -> bool:
        return not self.__eq__(other)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(repr(b) for b in self._bounds)})"


class LT(_Comparison):
    """Equal to a number or a time less than *bound*: ``ToolCall("pay", {"amount": LT(100)})``, ``call(**{"result.observed_at": LT("2026-12-10T10:00:00Z")})``. Times are ``datetime`` or ISO 8601 text."""

    def __init__(self, bound: Any) -> None:
        super().__init__(bound)

    def _holds(self, actual: Any) -> bool:
        return bool(actual < self._keys[0])


class LE(_Comparison):
    """Equal to a number or a time no greater than *bound*."""

    def __init__(self, bound: Any) -> None:
        super().__init__(bound)

    def _holds(self, actual: Any) -> bool:
        return bool(actual <= self._keys[0])


class GT(_Comparison):
    """Equal to a number or a time greater than *bound*."""

    def __init__(self, bound: Any) -> None:
        super().__init__(bound)

    def _holds(self, actual: Any) -> bool:
        return bool(actual > self._keys[0])


class GE(_Comparison):
    """Equal to a number or a time no less than *bound*."""

    def __init__(self, bound: Any) -> None:
        super().__init__(bound)

    def _holds(self, actual: Any) -> bool:
        return bool(actual >= self._keys[0])


class BETWEEN(_Comparison):
    """Equal to a number or a time from *low* to *high*, both included: ``BETWEEN(1, 30)``."""

    def __init__(self, low: Any, high: Any) -> None:
        super().__init__(low, high)
        if self._keys[0] > self._keys[1]:
            raise ValueError(f"BETWEEN needs low <= high, got {low!r} and {high!r}")

    def _holds(self, actual: Any) -> bool:
        return bool(self._keys[0] <= actual <= self._keys[1])


class ONE_OF:
    """Equal to a value equal to one of *values* (which may be matchers): ``call(ONE_OF("get_weather", "get_forecast"))``."""

    __slots__ = ("_values",)

    def __init__(self, *values: Any) -> None:
        if not values:
            raise ValueError(f"{type(self).__name__} needs at least one value")
        self._values = values

    def __eq__(self, other: Any) -> bool:
        return any(value == other for value in self._values)

    def __ne__(self, other: Any) -> bool:
        return not self.__eq__(other)

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(repr(v) for v in self._values)})"


class NONE_OF(ONE_OF):
    """Equal to a value equal to none of *values*: ``call(NONE_OF("door.lock", "door.unlock"), caller="Observation")``. A missing attribute still does not match: a condition needs the attribute."""

    __slots__ = ()

    def __eq__(self, other: Any) -> bool:
        return not super().__eq__(other)
