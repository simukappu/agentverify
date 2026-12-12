"""Assertion results per assertion, for live runs.

Outside a live run, an ``assert_*`` raises on failure as usual. During a live run (``--agentverify-live``), each one records whether it passed and lets the test go on, so every assertion of the test is judged on every run; the run fails at the end if any of them failed. Plain ``assert`` statements and errors that are not agentverify's still stop the run; ``assert_that`` counts a plain condition the same way. Inside ``with raising():`` assertions raise and are not recorded, for a helper that acts on their failure.
"""

from __future__ import annotations

import contextlib
import functools
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional, TypeVar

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

    def add(self, name: str, tag: Optional[str], error: Optional[AgentVerifyError], exact: bool = False) -> None:
        """Record one assertion. A function's name gets its occurrence (``assert_tool_calls#2``); a name the test gave (*exact*) is kept as it is, and only a repeat gets one (``A-4#2``)."""
        with self._lock:
            count = self._counts[name] = self._counts.get(name, 0) + 1
            self.checks.append(Check(name if exact and count == 1 else f"{name}#{count}", tag, error is None, error))

    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if not check.passed]


_collector: Optional[Collector] = None
# Inside raising(): assertions raise as outside a live run. Per thread and per async task.
_raising: ContextVar[bool] = ContextVar("agentverify_raising", default=False)


@contextlib.contextmanager
def raising() -> Iterator[None]:
    """Inside this block, agentverify's assertions raise on failure and are not recorded, even during a live run.

    It holds in the thread or async task that enters it, and in tasks started from it. A plain thread or an executor does not inherit it: run the assertion in the same thread, or through ``contextvars.copy_context().run``.

    For a helper that calls an assertion to act on its failure (compare it with another check, turn it into its own error): during a live run, an assertion records its result and returns, so the helper would see no failure. What the helper then reports is up to it::

        with agentverify.raising():
            try:
                assert_tool_calls_allowed(result, allowed=policy)
            except ToolPolicyError:
                ...
    """
    previous = _raising.get()
    _raising.set(True)
    try:
        yield
    finally:
        _raising.set(previous)  # not reset(): a block may be left in another context (an async fixture's teardown)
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
        if collector is None or getattr(_depth, "value", 0) or _raising.get():
            return fn(*args, **kwargs)  # type: ignore[no-any-return]
        given = kwargs.get("name") if getattr(fn, "_named", False) else None
        _depth.value = 1
        try:
            fn(*args, **kwargs)
        except AgentVerifyError as exc:
            collector.add(given or name, kwargs.get("tag"), exc, exact=given is not None)
        else:
            collector.add(given or name, kwargs.get("tag"), None, exact=given is not None)
        finally:
            _depth.value = 0
        return None

    return wrapper  # type: ignore[return-value]
