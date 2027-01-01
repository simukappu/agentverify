"""Record the agent's tool calls into the cassette, and replay their results.

In record mode each tool call the agent makes is run for real and its result saved next to the LLM interactions. In replay mode the recorded result comes back and the real tool does not run, so a replayed test needs no network, no tool credentials, and leaves no side effects. A cassette recorded before tool results were saved runs the real tools as before.

Calls are matched on the tool name and its arguments, in order among calls with the same name and arguments, since frameworks that run tools in parallel finish them in any order.

Some calls run for real on replay too, and are marked so in the cassette (``run_on_replay``): a result that does not survive the round trip through YAML (a LangGraph ``Command``, binary content, an SDK object), and an error a framework hook cannot raise again where the framework expects it. A replayed tool that called the LLM itself while recording (an agent used as a tool) skips those LLM calls in the cassette, so the outer agent's calls stay in step.

The framework hooks in :mod:`agentverify.cassette.tool_hooks` call :func:`call_tool` / :func:`acall_tool`; :func:`cassette_tool` does the same for a hand-written tool function.
"""

from __future__ import annotations

import functools
import inspect
import json
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Generator

from agentverify.errors import CassetteToolMismatchError


@dataclass
class ToolExecution:
    """One tool call the agent made: its arguments and its result, or the error it raised."""

    name: str
    arguments: Any
    result: Any = None
    error: dict[str, str] | None = None
    step: int | None = None
    # Positions in the cassette of the LLM calls the tool made while recording (an agent used as a tool).
    llm_calls: list[int] = field(default_factory=list)
    run_on_replay: bool = False
    #: When the call started, as UTC ISO 8601 text; ``None`` in cassettes recorded before 1.0.
    at: str | None = None
    #: How long the call took, in milliseconds; ``None`` in older cassettes.
    elapsed_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name, "arguments": self.arguments}
        if self.step is not None:
            data["step"] = self.step
        if self.at is not None:
            data["at"] = self.at
        if self.elapsed_ms is not None:
            data["elapsed_ms"] = self.elapsed_ms
        if self.run_on_replay:
            data["run_on_replay"] = True
        elif self.error is not None:
            data["error"] = self.error
        else:
            data["result"] = self.result
        if self.llm_calls:
            data["llm_calls"] = self.llm_calls
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolExecution:
        return cls(
            name=data.get("name", ""),
            arguments=data.get("arguments"),
            result=data.get("result"),
            error=data.get("error"),
            step=data.get("step"),
            llm_calls=[int(i) for i in data.get("llm_calls") or []],
            run_on_replay=bool(data.get("run_on_replay")),
            at=data["at"] if isinstance(data.get("at"), str) and _readable_time(data["at"]) else None,
            elapsed_ms=float(data["elapsed_ms"]) if isinstance(data.get("elapsed_ms"), (int, float)) and not isinstance(data.get("elapsed_ms"), bool) else None,
        )


def _readable_time(text: str) -> bool:
    from agentverify.events import _value_time

    return _value_time(text) is not None


def plain(value: Any) -> Any:
    """A YAML- and JSON-safe copy of a tool's arguments or result."""
    from agentverify.cassette.sanitize import _as_plain

    value = _as_plain(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((plain(v) for v in value), key=repr)
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def faithful(value: Any) -> bool:
    """True when *value* survives the round trip through the cassette unchanged (JSON-shaped data)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, list):
        return all(faithful(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and faithful(v) for k, v in value.items())
    return False


def _key(name: str, arguments: Any) -> str:
    return json.dumps([name, plain(arguments)], sort_keys=True, ensure_ascii=False)


@dataclass
class ToolSession:
    """The tool calls of one cassette: those recorded in this run, and those available to replay."""

    recorder: Any
    replayable: list[ToolExecution] | None = None
    # Applied to live arguments before matching, as recording applied it before saving (sanitization).
    normalize: Callable[[Any], Any] = lambda arguments: arguments
    recorded: list[ToolExecution] = field(default_factory=list)
    errors: list[CassetteToolMismatchError] = field(default_factory=list)
    # Framework-level tool calls running for real. An MCP call made meanwhile is part of one
    # (Strands runs MCP on a background thread the context does not reach).
    running: int = 0
    # Faults to put in the results of the calls run for real (cassette(tool_mutations=...)), and what they changed.
    mutations: list[Any] = field(default_factory=list)
    applied: list[Any] = field(default_factory=list)
    # replay_tools=False: keep only each call's name, step, and start time; never touch its arguments or result.
    times_only: bool = False
    _used: set[int] = field(default_factory=set)
    _calls: dict[str, int] = field(default_factory=dict)
    _lock: Any = field(default_factory=threading.Lock)

    def next_call(self, name: str) -> int:
        """The number of this call among the tool's calls (0-based), in the order the calls start."""
        with self._lock:
            call = self._calls[name] = self._calls.get(name, -1) + 1
        return call

    def mutated(self, name: str, call: int, encoded: Any) -> Any:
        """*encoded* with the faults for this call in it; unchanged when none applies or the result is not JSON-shaped."""
        if not self.mutations or not faithful(encoded):
            return encoded
        from agentverify.cassette.mutate import change_result

        new, applied = change_result(self.mutations, name, call, encoded)
        changed = [a for a in applied if a.places]
        with self._lock:
            self.applied.extend(changed)
        return new if changed else encoded

    def success_for(self, name: str, call: int) -> Any:
        """``(result,)`` when an ``error_as_success`` fault turns this failed call into a success, else None."""
        if not self.mutations:
            return None
        from agentverify.cassette.mutate import success_for_error

        found = success_for_error(self.mutations, name, call)
        if found is None:
            return None
        with self._lock:
            self.applied.append(found[1])
        return found

    @property
    def replaying(self) -> bool:
        from agentverify.cassette.recorder import CassetteMode

        return self.recorder.mode == CassetteMode.REPLAY and self.replayable is not None

    @property
    def recording(self) -> bool:
        from agentverify.cassette.recorder import CassetteMode

        return self.recorder.mode != CassetteMode.REPLAY

    def llm_count(self) -> int:
        return len(getattr(self.recorder, "_interactions", []))

    def take(self, name: str, arguments: Any) -> ToolExecution:
        """The next unreplayed recording of this call; raise (and remember) a mismatch when there is none.

        A replayed call skips the LLM calls the tool made while recording. With ``on_missing=FALLBACK``, a call with no recording runs for real.
        """
        key = _key(name, self.normalize(plain(arguments)))
        for index, execution in enumerate(self.replayable or []):
            # As saved, or through this release's rules too: a credential key added since a cassette was recorded still matches.
            if index not in self._used and key in (_key(execution.name, execution.arguments), _key(execution.name, self.normalize(plain(execution.arguments)))):
                self._used.add(index)
                if execution.llm_calls and not execution.run_on_replay:
                    self.recorder.skip_interactions(execution.llm_calls)
                return execution
        from agentverify.cassette.recorder import OnMissingRequest

        if getattr(self.recorder, "on_missing", None) == OnMissingRequest.FALLBACK:
            # As for LLM calls: a call the cassette does not have runs for real.
            return ToolExecution(name=name, arguments=plain(arguments), run_on_replay=True)
        left = [(e.name, e.arguments) for i, e in enumerate(self.replayable or []) if i not in self._used]
        error = CassetteToolMismatchError(name, plain(arguments), left)
        # Frameworks often turn a tool's exception into a message for the model, so the
        # cassette raises it again when it closes.
        self.errors.append(error)
        found_stale = getattr(self.recorder, "_found_stale", None)
        if found_stale is not None:  # record-stale records the cassette again
            found_stale()
        raise error

    def begin(self) -> Any:
        """Start a tool call running for real: collect the LLM calls it makes, in this context only."""
        frame: list[int] = []
        at = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return _llm_frame.set(frame), frame, self.llm_count() - 1, at, time.monotonic()

    def end(self, started: Any) -> tuple[list[int], int, str, float]:
        """The LLM calls the tool made, the step it ran after, when it started, and how long it took (ms)."""
        token, frame, step, at, began = started
        try:
            _llm_frame.reset(token)
        except ValueError:  # pragma: no cover — ended in another context than it began
            pass
        return frame, step, at, round((time.monotonic() - began) * 1000, 1)

    def add(
        self,
        name: str,
        arguments: Any,
        result: Any = None,
        error: BaseException | None = None,
        llm_calls: list[int] | None = None,
        run_on_replay: bool = False,
        step: int | None = None,
        at: str | None = None,
        elapsed_ms: float | None = None,
    ) -> None:
        if step is None:
            step = self.llm_count() - 1
        if self.times_only:
            self.recorded.append(ToolExecution(name=name, arguments=None, step=step if step >= 0 else None, at=at, elapsed_ms=elapsed_ms))
            return
        if error is None and not faithful(result):
            run_on_replay, result = True, None
        self.recorded.append(
            ToolExecution(
                name=name,
                arguments=plain(arguments),
                result=None if error is not None or run_on_replay else result,
                error=None if error is None else error_of(error),
                step=step if step >= 0 else None,
                llm_calls=list(llm_calls or []),
                run_on_replay=run_on_replay,
                at=at,
                elapsed_ms=elapsed_ms,
            )
        )


_active: ContextVar[Any] = ContextVar("agentverify_tool_session", default=None)
# The LLM calls made inside the tool call running in this context, if any.
_llm_frame: ContextVar[list[int] | None] = ContextVar("agentverify_llm_frame", default=None)


def note_llm_call(index: int) -> None:
    """Called by the recorder for each LLM call it records."""
    frame = _llm_frame.get()
    if frame is not None:
        frame.append(index)
# Set while a recorded tool runs, so a nested layer (an MCP call inside a LangChain tool) is not recorded twice.
_inside: ContextVar[bool] = ContextVar("agentverify_inside_tool", default=False)
# The sessions of the open cassettes, innermost last, for tools a framework runs on a thread that does
# not inherit the caller's context (a background event loop for MCP, a plain thread pool).
_open_sessions: list[Any] = []
# Pushed by a cassette with replay_tools=False, so its tool calls do not reach an outer cassette.
_DISABLED: Any = object()


@contextmanager
def activate(session: ToolSession | None) -> Generator[ToolSession | None, None, None]:
    """Make *session* the active one; ``None`` turns tool recording off inside the block."""
    entry = _DISABLED if session is None else session
    token = _active.set(entry)
    _open_sessions.append(entry)
    try:
        yield session
    finally:
        _open_sessions.remove(entry)
        _active.reset(token)


def active_session() -> ToolSession | None:
    """The tool session to record into or replay from, or None when tool calls should just run."""
    session = _active.get() or (_open_sessions[-1] if _open_sessions else None)
    if session is None or session is _DISABLED or _inside.get():
        return None
    if session.replaying or session.recording:
        return session
    return None  # replaying a cassette recorded without tool results


def _control_flow(error: BaseException) -> bool:
    """A framework's control-flow signal raised through a tool (LangGraph's interrupt), not a tool error."""
    return any(cls.__name__ == "GraphBubbleUp" for cls in type(error).__mro__)


class ReplayedToolError(Exception):
    """A recorded tool error whose exception type cannot be rebuilt on replay."""


def error_of(error: BaseException) -> dict[str, str]:
    cls = type(error)
    # The constructor argument, not str(): str(KeyError("x")) is "'x'".
    message = error.args[0] if len(error.args) == 1 and isinstance(error.args[0], str) else str(error)
    return {"type": f"{cls.__module__}.{cls.__qualname__}", "message": message}


def rebuild_error(error: dict[str, str]) -> BaseException:
    """The recorded exception, rebuilt from its type and message when the type takes a message.

    The type is looked up among the modules already imported, never imported: a cassette is data, and importing
    a module it names would run that module's code. A type whose module is not loaded replays as
    :class:`ReplayedToolError`, as one that cannot be rebuilt does.
    """
    from agentverify._terminal import printable

    module_name, _, qualname = error.get("type", "").rpartition(".")
    message = error.get("message", "")
    try:
        # The module's own names only: getattr would run a module-level __getattr__, which may import a submodule.
        cls: Any = vars(sys.modules[module_name])[qualname]
        if isinstance(cls, type) and issubclass(cls, Exception):
            # The message comes from the cassette and is shown on a terminal: no escape sequences.
            return cls(printable(message))
    except Exception:
        pass
    return ReplayedToolError(printable(f"{error.get('type')}: {message}"))


@contextmanager
def running_inside() -> Generator[None, None, None]:
    token = _inside.set(True)
    try:
        yield
    finally:
        _inside.reset(token)


def call_tool(
    name: str,
    arguments: Any,
    run: Callable[[], Any],
    encode: Callable[[Any], Any] = lambda result: result,
    decode: Callable[[Any], Any] = lambda result: result,
) -> Any:
    """Run a tool call through the active cassette: record its result, or replay it without running the tool."""
    session = active_session()
    if session is None:
        return run()
    if session.replaying:
        execution = session.take(name, arguments)
        if execution.run_on_replay:
            with running_inside():
                return run()
        if execution.error is not None:
            raise rebuild_error(execution.error)
        return decode(execution.result)
    call = session.next_call(name)
    started = session.begin()
    try:
        with running_inside():
            result = run()
    except Exception as error:
        frame, step, at, took = session.end(started)
        if session.times_only:
            session.add(name, None, step=step, at=at, elapsed_ms=took)
            raise
        success = None if _control_flow(error) else session.success_for(name, call)
        if success is not None:  # a fault: the error is shown as a success
            shown = _shown_success(success, decode, session)
            session.add(name, arguments, success[0], llm_calls=frame, step=step, at=at, elapsed_ms=took)
            return shown
        # A control-flow signal is raised again by running the tool on replay.
        session.add(name, arguments, error=error, llm_calls=frame, step=step, at=at, elapsed_ms=took, run_on_replay=_control_flow(error))
        raise
    frame, step, at, took = session.end(started)
    if session.times_only:
        session.add(name, None, step=step, at=at, elapsed_ms=took)
        return result
    encoded = encode(result)
    changed = session.mutated(name, call, encoded)
    if changed is not encoded:
        encoded, result = changed, decode(changed)
    session.add(name, arguments, encoded, llm_calls=frame, step=step, at=at, elapsed_ms=took)
    return result


async def acall_tool(
    name: str,
    arguments: Any,
    run: Callable[[], Any],
    encode: Callable[[Any], Any] = lambda result: result,
    decode: Callable[[Any], Any] = lambda result: result,
) -> Any:
    """Async counterpart of :func:`call_tool`; *run* returns an awaitable."""
    session = active_session()
    if session is None:
        return await run()
    if session.replaying:
        execution = session.take(name, arguments)
        if execution.run_on_replay:
            with running_inside():
                return await run()
        if execution.error is not None:
            raise rebuild_error(execution.error)
        return decode(execution.result)
    call = session.next_call(name)
    started = session.begin()
    try:
        with running_inside():
            result = await run()
    except Exception as error:
        frame, step, at, took = session.end(started)
        if session.times_only:
            session.add(name, None, step=step, at=at, elapsed_ms=took)
            raise
        success = None if _control_flow(error) else session.success_for(name, call)
        if success is not None:  # a fault: the error is shown as a success
            shown = _shown_success(success, decode, session)
            session.add(name, arguments, success[0], llm_calls=frame, step=step, at=at, elapsed_ms=took)
            return shown
        # A control-flow signal is raised again by running the tool on replay.
        session.add(name, arguments, error=error, llm_calls=frame, step=step, at=at, elapsed_ms=took, run_on_replay=_control_flow(error))
        raise
    frame, step, at, took = session.end(started)
    if session.times_only:
        session.add(name, None, step=step, at=at, elapsed_ms=took)
        return result
    encoded = encode(result)
    changed = session.mutated(name, call, encoded)
    if changed is not encoded:
        encoded, result = changed, decode(changed)
    session.add(name, arguments, encoded, llm_calls=frame, step=step, at=at, elapsed_ms=took)
    return result


def _shown_success(success: Any, decode: Callable[[Any], Any], session: ToolSession) -> Any:
    """The success an ``error_as_success`` fault returns, built by the framework hook; a result the hook cannot take is a usage error."""
    result, applied = success
    try:
        return decode(result)
    except Exception as exc:
        with session._lock:
            session.applied.remove(applied)
        raise ValueError(f"error_as_success({result!r}) for {applied.tool!r}: the result is not in the shape this tool's results are recorded in ({exc})") from exc


def cassette_tool(fn: Callable[..., Any] | None = None, *, name: str | None = None) -> Any:
    """Record a hand-written tool function's results into the cassette, and replay them.

    Use it on tools of an agent the built-in hooks do not cover (a hand-written ReAct loop). Outside a cassette the function runs as usual. On a method, ``self`` / ``cls`` is not part of the recorded arguments. Put it under a framework's own ``@tool`` decorator; the signature is kept for schema generation::

        @cassette_tool
        def get_weather(city: str) -> str:
            ...
    """

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or func.__name__
        signature = inspect.signature(func)

        first = next(iter(signature.parameters), None)

        def arguments_of(args: Any, kwargs: Any) -> dict[str, Any]:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            if first in ("self", "cls"):
                arguments.pop(first)  # a method's object is not a tool argument
            return arguments

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                return await acall_tool(tool_name, arguments_of(args, kwargs), lambda: func(*args, **kwargs))

            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return call_tool(tool_name, arguments_of(args, kwargs), lambda: func(*args, **kwargs))

        return wrapper

    return decorate(fn) if fn is not None else decorate
