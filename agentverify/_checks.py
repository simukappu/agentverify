"""Assertion results per assertion, for live runs.

Outside a live run, an ``assert_*`` raises on failure as usual. During a live run (``--agentverify-live``), each one records whether it passed and lets the test go on, so every assertion of the test is judged on every run; the run fails at the end if any of them failed. Plain ``assert`` statements and errors that are not agentverify's still stop the run.
"""

from __future__ import annotations

import functools
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar

from agentverify.errors import AgentVerifyError

F = TypeVar("F", bound=Callable[..., Any])


@dataclass
class Check:
    """One assertion of one live run: ``assertion`` is its function name and its occurrence in the test (``assert_tool_calls#2``)."""

    assertion: str
    tag: Optional[str]
    passed: bool
    error: Optional[AgentVerifyError] = None


@dataclass
class Collector:
    checks: list[Check] = field(default_factory=list)
    _counts: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, name: str, tag: Optional[str], error: Optional[AgentVerifyError]) -> None:
        with self._lock:
            count = self._counts[name] = self._counts.get(name, 0) + 1
            self.checks.append(Check(f"{name}#{count}", tag, error is None, error))

    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if not check.passed]


_collector: Optional[Collector] = None
# An assertion that calls another one counts once: only the outermost is recorded.
_depth = threading.local()


def start() -> Collector:
    global _collector
    _collector = Collector()
    return _collector


def stop() -> None:
    global _collector
    _collector = None


def checked(fn: F) -> F:
    """Record *fn*'s outcome during a live run instead of raising; its ``tag=`` goes with the record."""
    name = fn.__name__

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        __tracebackhide__ = True
        collector = _collector
        if collector is None or getattr(_depth, "value", 0):
            return fn(*args, **kwargs)  # type: ignore[no-any-return]
        _depth.value = 1
        try:
            fn(*args, **kwargs)
        except AgentVerifyError as exc:
            collector.add(name, kwargs.get("tag"), exc)
        else:
            collector.add(name, kwargs.get("tag"), None)
        finally:
            _depth.value = 0
        return None

    return wrapper  # type: ignore[return-value]
