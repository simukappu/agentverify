"""LLM Cassette Recorder — VCR-style record/replay for LLM API calls.

Provides :class:`LLMCassetteRecorder` which intercepts LLM SDK chat completion calls, records request/response pairs to a YAML cassette file, and replays them for deterministic testing.
"""

from __future__ import annotations

import threading
from contextvars import ContextVar
from dataclasses import replace

import copy
import json
import re

import time
import warnings
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Union

from agentverify.cassette.adapters.base import (
    LLMProviderAdapter,
    NormalizedRequest,
    NormalizedResponse,
    with_call_ids,
)
from agentverify.cassette.drift import check_drift, compile_ignore, describe, drift
from agentverify.cassette.texts import _SYSTEM_KEYS
from agentverify.cassette.expiry import MaxAge, check_on_expired, expiry, parse_max_age
from agentverify.cassette.io import _build_document, _parse_interactions, load_document, save_document
from agentverify.cassette.sanitize import (
    DEFAULT_PATTERNS,
    SanitizePattern,
    sanitize_interactions,
    sanitize_tool_arguments,
    sanitize_tool_executions,
)
from agentverify.cassette.tools import ToolExecution, ToolSession
from agentverify.errors import CassetteRequestMismatchError, _own_error
from agentverify.models import ExecutionResult, TokenUsage, ToolCall, attribute_agents, handoff_target


class CassetteMode(Enum):
    """Operating mode for the cassette recorder."""

    RECORD = "record"
    REPLAY = "replay"
    AUTO = "auto"
    #: Replay the cassette if its file exists, else record it (call the real API and save).
    RECORD_MISSING = "record-missing"
    #: Record the cassettes that do not exist, are expired, or no longer match (re-running the test), and replay the rest.
    RECORD_STALE = "record-stale"


def _request_to_context(request: NormalizedRequest | None) -> dict[str, Any] | None:
    """Snapshot a NormalizedRequest into a Step.input_context dict.

    The snapshot contains the ``messages`` list (immutable copy) and the model name.  Used by :func:`assert_step_uses_result_from` to detect data flow between steps.
    """
    if request is None:
        return None
    return {
        "messages": list(request.messages),
        "model": request.model,
    }


class OnMissingRequest(Enum):
    """Behaviour when a request has no matching cassette entry during replay."""


    ERROR = "error"
    FALLBACK = "fallback"


# ---------------------------------------------------------------------------
# Provider resolution
# ---------------------------------------------------------------------------

_PROVIDER_REGISTRY: dict[str, type[LLMProviderAdapter]] = {}


def _resolve_provider(provider: str | LLMProviderAdapter) -> LLMProviderAdapter:
    """Resolve a provider string or instance to an adapter instance."""
    if isinstance(provider, LLMProviderAdapter):
        return provider

    # Lazy-populate the registry on first call.
    if not _PROVIDER_REGISTRY:
        try:
            from agentverify.cassette.adapters.openai import OpenAIAdapter
            _PROVIDER_REGISTRY["openai"] = OpenAIAdapter
        except Exception:  # pragma: no cover
            pass
        try:
            from agentverify.cassette.adapters.bedrock import BedrockAdapter
            _PROVIDER_REGISTRY["bedrock"] = BedrockAdapter
        except Exception:  # pragma: no cover
            pass
        try:
            from agentverify.cassette.adapters.gemini import GeminiAdapter
            _PROVIDER_REGISTRY["gemini"] = GeminiAdapter
        except Exception:  # pragma: no cover
            pass
        try:
            from agentverify.cassette.adapters.anthropic import AnthropicAdapter
            _PROVIDER_REGISTRY["anthropic"] = AnthropicAdapter
        except Exception:  # pragma: no cover
            pass
        try:
            from agentverify.cassette.adapters.litellm import LiteLLMAdapter
            _PROVIDER_REGISTRY["litellm"] = LiteLLMAdapter
        except Exception:  # pragma: no cover
            pass

    adapter_cls = _PROVIDER_REGISTRY.get(provider)
    if adapter_cls is None:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            f"Available providers: {sorted(_PROVIDER_REGISTRY.keys())}"
        )
    return adapter_cls()


# ---------------------------------------------------------------------------
# LLMCassetteRecorder
# ---------------------------------------------------------------------------


class LLMCassetteRecorder:
    """VCR-style recorder/replayer for LLM API calls.

    Usage::

        with LLMCassetteRecorder("tests/cassettes/my_test.yaml", provider="openai") as rec:
            # Your agent code that calls the LLM goes here.
            ...
        result = rec.to_execution_result()
    """

    def __init__(
        self,
        cassette_path: Path | str,
        mode: Union[CassetteMode, str] = CassetteMode.AUTO,
        on_missing: Union[OnMissingRequest, str] = OnMissingRequest.ERROR,
        provider: str | LLMProviderAdapter = "openai",
        match_requests: bool = True,
        sanitize: bool | list[SanitizePattern] = True,
        replay_tools: bool = True,
        match_ignore: list[str] | None = None,
        max_age: MaxAge = None,
        on_expired: str = "error",
        drift: str = "off",
        drift_ignore: list[str] | None = None,
        tool_mutations: list[Any] | None = None,
        before_write: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.cassette_path = Path(cassette_path)
        if before_write is not None and not callable(before_write):
            raise TypeError(f"before_write must be a function of the cassette document, got {type(before_write).__name__}")
        #: Called with a copy of each cassette document before it is written; raising stops the write.
        self.before_write = before_write
        self.tool_mutations = list(tool_mutations or [])
        if self.tool_mutations and not replay_tools:
            raise ValueError("tool_mutations needs replay_tools=True: the faults go in through the cassette's tool calls")
        self._mutations: list[Any] = []
        self.drift = check_drift(drift)
        self._drift_ignore = compile_ignore(drift_ignore)
        self.max_age = parse_max_age(max_age)
        self.on_expired = check_on_expired(on_expired)
        self.replay_tools = replay_tools
        self._match_ignore = [re.compile(p) for p in match_ignore or []]
        # Set by the cassette fixture, for the stale-cassette summary at the end of the run.
        self.test_id: str | None = None
        # Set by the cassette fixture for a live run saved as a sample: its run and test, kept in the cassette's metadata.
        self.sample: dict[str, Any] | None = None
        self._request_errors: list[CassetteRequestMismatchError] = []
        # The mode's value (``"replay"``, ``"record-missing"``) as the fixture and --cassette-mode take it; anything else is an error, not a silent live call.
        if isinstance(mode, str):
            mode = CassetteMode(mode)
        elif not isinstance(mode, CassetteMode):
            raise TypeError(f"mode must be a CassetteMode or its value, such as \"replay\"; got {type(mode).__name__}")
        self._requested_mode = mode
        if isinstance(on_missing, str):
            on_missing = OnMissingRequest(on_missing)
        elif not isinstance(on_missing, OnMissingRequest):
            raise TypeError(f"on_missing must be an OnMissingRequest or its value, such as \"fallback\"; got {type(on_missing).__name__}")
        self.on_missing = on_missing
        self.match_requests = match_requests
        self._adapter = _resolve_provider(provider)

        # Resolve sanitize patterns. None means the defaults, as in the sanitize functions: only False turns redaction off.
        if sanitize is True or sanitize is None:
            self._sanitize_patterns: list[SanitizePattern] | None = DEFAULT_PATTERNS
        elif sanitize is False:
            self._sanitize_patterns = None
        else:
            self._sanitize_patterns = sanitize

        # The recording a record-stale run writes over, for the summary's diff.
        self._previous: str | None = None
        # Resolve AUTO, RECORD_MISSING, and RECORD_STALE based on file existence (and, for RECORD_STALE, on age and matching).
        if mode == CassetteMode.RECORD_STALE:
            self._auto_passthrough = False
            self.mode = CassetteMode.REPLAY if self.cassette_path.exists() and not self._stale() else CassetteMode.RECORD
            if self.mode == CassetteMode.RECORD and self.cassette_path.exists():
                self._previous = self.cassette_path.read_text(encoding="utf-8")
        elif mode == CassetteMode.RECORD_MISSING:
            self._auto_passthrough = False
            self.mode = CassetteMode.REPLAY if self.cassette_path.exists() else CassetteMode.RECORD
        elif mode == CassetteMode.AUTO:
            if self.cassette_path.exists():
                self.mode = CassetteMode.REPLAY
            else:
                # No cassette file: call real LLM API but don't save.
                # Use RECORD mode explicitly to create cassette files.
                self._auto_passthrough = True
                self.mode = CassetteMode.AUTO
        else:
            self._auto_passthrough = False
            self.mode = mode

        # Interactions recorded/loaded for this session.
        self._interactions: list[tuple[NormalizedRequest, NormalizedResponse]] = []

        # Probe events observed during the session, as a flat list of
        # ``("enter"|"exit", handle_id, name_or_None, output_or_None)``.
        # Interleaved with interaction indices to reconstruct step
        # boundaries in ``to_execution_result``.
        self._probe_events: list[tuple[str, int, str | None, Any]] = []
        # Tool results attached directly to probe handles.
        self._probe_tool_results: dict[int, list[Any]] = {}
        # Error flags aligned with _probe_tool_results entries.
        self._probe_tool_results_meta: dict[int, list[bool]] = {}
        # For each interaction, the probe-handle stack at lookup() time.
        self._interaction_probe_stack: list[list[int]] = []
        self._next_probe_handle_id: int = 0
        # Per asyncio task, so concurrent agents inside step_probe blocks keep their own stacks. A thread
        # that does not inherit the context (a plain thread, an executor) sees the shared stack instead.
        self._probe_stack: ContextVar[tuple[int, ...] | None] = ContextVar(f"agentverify_probe_stack_{id(self)}", default=None)
        self._shared_probe_stack: list[int] = []
        # Threads may record and replay at the same time.
        self._lock = threading.RLock()

        # Replay: how many interactions have been returned, and which ones.
        self._replay_index: int = 0
        self._used: set[int] = set()
        self._keys: dict[int, tuple[str, str]] = {}

        # Fill-ins for recorded streams the caller has not finished reading.
        self._pending_streams: list[Any] = []

        # Load existing cassette when replaying. A cassette recorded without
        # tool results has no tool_executions key, and its tools run for real.
        self._recorded_tools: list[ToolExecution] | None = None
        # The start times a replay_tools=False recording kept (name, step, at; no arguments).
        self._tool_times: list[ToolExecution] = []
        if self.mode == CassetteMode.REPLAY:
            if not self.cassette_path.exists():
                from agentverify.errors import CassetteNotFoundError

                raise CassetteNotFoundError(str(self.cassette_path))
            document = load_document(self.cassette_path)
            if self.tool_mutations:  # as mutate_cassette() would write it
                from agentverify.cassette.mutate import mutate_document

                self._mutations = mutate_document(document, self.tool_mutations)
            self._metadata, self._interactions = _parse_interactions(document)
            if isinstance(document.get("tool_executions"), list):
                self._recorded_tools = [ToolExecution.from_dict(e) for e in document["tool_executions"]]
            if isinstance(document.get("tool_times"), list):
                self._tool_times = [ToolExecution.from_dict({**e, "arguments": None}) for e in document["tool_times"] if isinstance(e, dict)]
            self._interaction_probe_stack = [[] for _ in self._interactions]
        else:
            self._metadata: dict[str, Any] = {}
        self._tool_session: ToolSession | None = None
        self._tool_ctx: Any = None

        # Track whether the patch context manager is active.
        self._patch_ctx: Any = None

        # Timing for latency assertion.
        self._start_time: float | None = None
        self._duration_ms: float | None = None

    # -- Context manager -----------------------------------------------------

    def __enter__(self) -> LLMCassetteRecorder:
        """Apply the adapter's monkey-patch and activate probe session."""
        from agentverify.probe import _activate_session

        self._check_expiry()
        self._patch_ctx = self._adapter.patch(self)
        self._patch_ctx.__enter__()
        self._probe_ctx = _activate_session(self)
        self._probe_ctx.__enter__()
        from agentverify.cassette.tool_hooks import tool_hooks

        # With replay_tools=False the tools still run for real, but a recording keeps when each call started (tool_times).
        if self.replay_tools or self.mode != CassetteMode.REPLAY:
            patterns = self._sanitize_patterns
            self._tool_session = ToolSession(
                self,
                replayable=self._recorded_tools,
                normalize=(lambda a: a) if patterns is None else (lambda a: sanitize_tool_arguments(a, patterns)),
                mutations=self.tool_mutations,
                times_only=not self.replay_tools,
            )
        # With replay_tools=False this still shields the block from an outer cassette's tool session.
        self._tool_ctx = tool_hooks(self._tool_session)
        self._tool_ctx.__enter__()
        self._start_time = time.monotonic()
        return self

    def _stale(self) -> bool:
        """For record-stale: whether this existing cassette is to be recorded again (expired, or found not to match on an earlier run of the test)."""
        if str(self.cassette_path) in _rerecord:
            return True
        return self.max_age is not None and expiry(load_document(self.cassette_path).get("metadata") or {}, self.max_age) is not None

    def _check_expiry(self) -> None:
        """Fail (or warn) before replaying a cassette older than ``max_age``."""
        if self.mode != CassetteMode.REPLAY or self.max_age is None:
            return
        reason = expiry(self._metadata, self.max_age)
        if reason is None:
            return
        _stale_cassettes.append((str(self.cassette_path), self.test_id, reason))
        message = f"{self.cassette_path}: {reason}. Re-record it with --cassette-mode=record."
        if self.on_expired == "warn":
            warnings.warn(message, UserWarning, stacklevel=3)
            return
        from agentverify.errors import CassetteExpiredError

        raise CassetteExpiredError(message)

    def __exit__(self, *args: Any) -> None:
        """Remove the monkey-patch and save the cassette if recording."""
        if self._start_time is not None:
            self._duration_ms = (time.monotonic() - self._start_time) * 1000
            self._start_time = None
        if getattr(self, "_probe_ctx", None) is not None:
            self._probe_ctx.__exit__(*args)
            self._probe_ctx = None
        if self._tool_ctx is not None:
            self._tool_ctx.__exit__(*args)
            self._tool_ctx = None
        if self._patch_ctx is not None:
            self._patch_ctx.__exit__(*args)
            self._patch_ctx = None
        for fill_in in self._pending_streams:
            fill_in()
        self._pending_streams = []

        # record-missing would replay a recording cut short by an error on every later run, so it keeps none.
        # record-stale keeps the old recording when the new one is cut short.
        failed_new = self._requested_mode in (CassetteMode.RECORD_MISSING, CassetteMode.RECORD_STALE) and args[0] is not None
        if self.mode == CassetteMode.RECORD and not failed_new:
            interactions = self._interactions
            recorded = [] if self._tool_session is None else self._tool_session.recorded
            tools = [e.to_dict() for e in recorded] if self.replay_tools and self._tool_session is not None else None
            if self._sanitize_patterns is not None:
                interactions = sanitize_interactions(interactions, self._sanitize_patterns)
                tools = None if tools is None else sanitize_tool_executions(tools, self._sanitize_patterns)
            document = _build_document(interactions, self._adapter.name, "", tools, self._saved_metadata())
            if not self.replay_tools and recorded:
                # Only the name, step, start time, and duration: no arguments or results, which replay_tools=False leaves out.
                document["tool_times"] = [{k: v for k, v in (("name", e.name), ("step", e.step), ("at", e.at), ("elapsed_ms", e.elapsed_ms)) if v is not None} for e in recorded]
            try:
                if self.before_write is not None:
                    self.before_write(copy.deepcopy(document))  # raises to stop the write; the old recording, if any, stays
            except Exception as blocked:
                if args[0] is not None:
                    return  # the test's own failure is the one to show; nothing is written
                pending = self._request_errors[:1] or (self._tool_session.errors[:1] if self._tool_session is not None else [])
                if pending:
                    raise pending[0] from blocked
                raise
            save_document(self.cassette_path, document)
            if self._requested_mode in (CassetteMode.RECORD_MISSING, CassetteMode.RECORD_STALE) and self._previous is None:
                _new_cassettes.append((str(self.cassette_path), self.test_id))
            elif self._previous is not None:
                _rerecorded.append((str(self.cassette_path), self.test_id, self._changes_since_previous()))
        # A mismatch raised inside the agent may have been caught by the framework
        # (and a tool error turned into a message for the model); fail the test here instead.
        if args[0] is None and self._request_errors:
            raise self._request_errors[0]
        if self._tool_session is not None and self._tool_session.errors and args[0] is None:
            raise self._tool_session.errors[0]
        # AUTO with no cassette file (passthrough): interactions are
        # collected in memory but never persisted to disk.

    def _changes_since_previous(self) -> list[str]:
        """Where the new recording differs from the one it replaced (``cassette_diff``'s default places)."""
        import tempfile

        from agentverify.cassette.diff import _diff

        with tempfile.TemporaryDirectory() as folder:
            previous = Path(folder) / f"previous{self.cassette_path.suffix}"
            previous.write_text(self._previous or "", encoding="utf-8")
            try:  # as request matching sees it: match_ignore applies
                return _diff(previous, self.cassette_path, [], False, self._ignore)
            except Exception:  # the new recording is saved; a summary line must not fail the test
                return ["(the previous recording could not be read)"]

    @property
    def mutations(self) -> list[Any]:
        """What ``tool_mutations`` changed: one ``AppliedMutation`` per tool call changed."""
        session = self._tool_session
        return self._mutations + (list(session.applied) if session is not None else [])

    def _saved_metadata(self) -> dict[str, Any] | None:
        """Metadata saved with a recording: a sample's run, and the faults put in by ``tool_mutations``, so a cassette holding them says so."""
        metadata: dict[str, Any] = {}
        if self.sample is not None:
            metadata["sample"] = self._sample_metadata()
        if self.mutations:
            metadata["mutations"] = sorted({m.kind for m in self.mutations})
        return metadata or None

    def _sample_metadata(self) -> dict[str, Any]:
        usages = [response.token_usage for _, response in self._interactions if response.token_usage is not None]
        return {
            **(self.sample or {}),
            "input_tokens": sum(u.input_tokens for u in usages),
            "output_tokens": sum(u.output_tokens for u in usages),
            "duration_ms": round(self._duration_ms or 0.0, 1),
        }

    # -- ProbeSession protocol ----------------------------------------------

    def probe_enter(self, name: str) -> int:
        with self._lock:
            handle_id = self._next_probe_handle_id
            self._next_probe_handle_id += 1
            self._probe_events.append(("enter", handle_id, name, None))
            stack = self._probe_stack.get()
            self._probe_stack.set((tuple(self._shared_probe_stack) if stack is None else stack) + (handle_id,))
            self._shared_probe_stack.append(handle_id)
        return handle_id

    def probe_exit(self, handle_id: int, output: Any) -> None:
        with self._lock:
            self._probe_events.append(("exit", handle_id, None, output))
            # Pop from the stack (may not be top of stack if non-LIFO usage).
            stack = self._probe_stack.get()
            if stack is not None:
                self._probe_stack.set(tuple(h for h in stack if h != handle_id))
            if handle_id in self._shared_probe_stack:
                self._shared_probe_stack.remove(handle_id)

    def _current_probe_stack(self) -> list[int]:
        stack = self._probe_stack.get()
        return list(self._shared_probe_stack if stack is None else stack)

    def probe_attach_tool_result(self, handle_id: int, result: Any, is_error: bool = False) -> None:
        with self._lock:
            self._probe_tool_results.setdefault(handle_id, []).append(result)
            self._probe_tool_results_meta.setdefault(handle_id, []).append(is_error)

    # -- Core operations -----------------------------------------------------

    def lookup(self, request: NormalizedRequest) -> NormalizedResponse | None:
        """Return the response recorded for *request*.

        Interactions are returned in recorded order, except that a request matching a later unplayed one gets that one: calls that overlapped while recording (``asyncio.gather``, threads) finish in an order that changes from run to run. Requests match on what the developer controls (model, tool names, system prompt, user text, and the length of the history), not on tool results.

        When ``match_requests`` is enabled, the incoming request is compared with the recorded one: model, tool names and schemas, the system prompt, and the text of user messages (not tool results, which carry the tools' output). A :class:`CassetteRequestMismatchError` is raised on a difference, signalling that the cassette is stale.

        When ``match_requests`` is disabled, the request is still matched to a recording the same way, but a difference does not raise.

        Returns:
            The next :class:`NormalizedResponse`, or ``None`` if all
            interactions have been consumed.
        """
        __tracebackhide__ = _own_error
        key = self._key(request)
        with self._lock:
            unused = [i for i in range(len(self._interactions)) if i not in self._used]
            if not unused:
                return None  # no more recorded interactions
            index = next((i for i in unused if key in self._recorded_keys(i)), unused[0])
            recorded_req, response = self._interactions[index]
            if self.match_requests or self.drift != "off":
                self._verify_request(index, recorded_req, request)
            # Tool calls recorded without an id get one here, so the framework and ToolCall.call_id agree.
            response = with_call_ids(response, self._adapter.call_id_prefix)
            self._interactions[index] = (recorded_req, response)
            self._consume(index)
        return response

    def _consume(self, index: int) -> None:
        self._used.add(index)
        self._replay_index += 1
        # The probe stack active at this lookup, for step reconstruction in to_execution_result.
        self._interaction_probe_stack[index] = self._current_probe_stack()

    def _recorded_keys(self, index: int) -> tuple[str, str]:
        """The recording's key as saved (sanitized then), and with this release's rules applied again, as the live
        request's is: a credential rule added since the recording keeps matching, and a custom pattern that does not
        give the same text when run twice still matches as saved."""
        if index not in self._keys:
            request = self._interactions[index][0]
            self._keys[index] = (self._key(request, sanitize=False), self._key(request))
        return self._keys[index]

    def _key(self, request: NormalizedRequest, sanitize: bool = True) -> str:
        """A request's identity for matching, from what the developer controls: model, tool names, system prompt, user text, and history length."""
        if sanitize and self._sanitize_patterns is not None:
            request = sanitize_interactions([(request, NormalizedResponse())], self._sanitize_patterns)[0][0]
        system = [self._ignore(s) for s in _system_texts(request)]
        user = [self._ignore(s) for s in _user_texts(request)]
        return json.dumps([request.model, self._extract_tool_names(request), system, user, len(request.messages or [])])

    @staticmethod
    def _extract_tool_names(req: NormalizedRequest) -> list[str]:
        """Extract sorted tool names from a NormalizedRequest."""
        if not req.tools:
            return []
        names: list[str] = []
        for tool in req.tools:
            # OpenAI format: {"type": "function", "function": {"name": ...}}
            func = tool.get("function", {}) if isinstance(tool, dict) else {}
            name = func.get("name", "") if isinstance(func, dict) else ""
            if not name:
                # Fallback: top-level "name" key (Bedrock, Anthropic, etc.)
                name = tool.get("name", "") if isinstance(tool, dict) else ""
            if name:
                names.append(name)
        return sorted(names)

    def _verify_request(
        self,
        index: int,
        recorded: NormalizedRequest,
        actual: NormalizedRequest,
    ) -> None:
        """Compare recorded and actual requests: match (when match_requests) and drift (when drift is on)."""
        __tracebackhide__ = _own_error
        if self._sanitize_patterns is not None:
            # The recording was sanitized when saved; compare like with like, both with this release's rules.
            actual = sanitize_interactions([(actual, NormalizedResponse())], self._sanitize_patterns)[0][0]
            again = sanitize_interactions([(recorded, NormalizedResponse())], self._sanitize_patterns)[0][0]
            # The recording with this release's rules applied, as the live request has them (a rule added since it was
            # recorded), when the rules give the same text a second time; a custom pattern that does not is compared as saved.
            if sanitize_interactions([(again, NormalizedResponse())], self._sanitize_patterns)[0][0] == again:
                recorded = again
        if self.match_requests:
            try:
                self._compare(index, recorded, actual)
            except CassetteRequestMismatchError as error:
                self._request_errors.append(error)
                _stale_cassettes.append((str(self.cassette_path), self.test_id, error.field))
                self._found_stale()
                raise
        if self.drift == "off":
            return
        places = drift(recorded, actual, index, self._drift_ignore, self._ignore)
        if not places:
            return
        _stale_cassettes.append((str(self.cassette_path), self.test_id, f"drift: {describe(places)}"))
        if self.drift == "fail":
            from agentverify.errors import CassetteDriftError

            error = CassetteDriftError(str(self.cassette_path), index, places)
            self._request_errors.append(error)  # type: ignore[arg-type]
            self._found_stale()
            raise error

    def _found_stale(self) -> None:
        """Called where a replay finds the cassette out of date (a mismatch, failing drift, a request or tool call with no recording)."""
        if self._requested_mode == CassetteMode.RECORD_STALE:
            _found_stale.append((self.test_id, str(self.cassette_path)))  # the plugin runs the test again, recording it

    def _compare(self, index: int, recorded: NormalizedRequest, actual: NormalizedRequest) -> None:
        __tracebackhide__ = _own_error
        # Check model name
        if recorded.model and actual.model and recorded.model != actual.model:
            raise CassetteRequestMismatchError(
                index=index,
                field="model",
                recorded=recorded.model,
                actual=actual.model,
            )

        # Check tool names (sorted for order-independent comparison)
        recorded_tools = self._extract_tool_names(recorded)
        actual_tools = self._extract_tool_names(actual)
        if recorded_tools and actual_tools and recorded_tools != actual_tools:
            raise CassetteRequestMismatchError(
                index=index,
                field="tools",
                recorded=recorded_tools,
                actual=actual_tools,
            )

        # Check each tool's parameter schema
        recorded_schemas, actual_schemas = _tool_schemas(recorded), _tool_schemas(actual)
        for name in sorted(set(recorded_schemas) & set(actual_schemas)):
            # An empty schema on either side (a cassette that did not record it) skips the check.
            if recorded_schemas[name] != actual_schemas[name] and _EMPTY_SCHEMA not in (recorded_schemas[name], actual_schemas[name]):
                raise CassetteRequestMismatchError(
                    index=index,
                    field=f"tool schema {name!r}",
                    recorded=recorded_schemas[name],
                    actual=actual_schemas[name],
                )

        # Check the prompt the developer wrote: system prompt and user message text
        for field, view in (("system prompt", _system_texts), ("user messages", _user_texts)):
            recorded_texts = [self._ignore(s) for s in view(recorded)]
            actual_texts = [self._ignore(s) for s in view(actual)]
            # A cassette that recorded no system prompt (or SDK object reprs, from older versions) skips the check.
            if not recorded_texts or any(_SDK_REPR.match(s) for s in recorded_texts):
                continue
            if recorded_texts != actual_texts:
                raise CassetteRequestMismatchError(
                    index=index,
                    field=field,
                    recorded="\n".join(recorded_texts),
                    actual="\n".join(actual_texts),
                )

    def _ignore(self, text: str) -> str:
        for pattern in self._match_ignore:
            text = pattern.sub("<ignored>", text)
        return text

    def record(
        self, request: NormalizedRequest, response: NormalizedResponse
    ) -> None:
        """Append a request/response pair to the session interactions."""
        from agentverify.cassette.tools import note_llm_call

        if self._adapter.model_in_request and request.model and not response.raw_metadata.get("model"):
            response.raw_metadata["model"] = request.model  # in place: discard() finds the response by identity
        with self._lock:
            self._interactions.append((request, response))
            index = len(self._interactions) - 1
            # Record the probe stack active at record time for step
            # reconstruction in to_execution_result.
            self._interaction_probe_stack.append(self._current_probe_stack())
            if self.mode == CassetteMode.REPLAY:
                self._used.add(index)  # a replay miss answered live
        note_llm_call(index)

    def skip_interactions(self, indices: list[int]) -> None:
        """Pass over the LLM calls a replayed tool made while recording (an agent used as a tool), by their position."""
        with self._lock:
            for index in indices:
                if 0 <= index < len(self._interactions) and index not in self._used:
                    self._consume(index)

    def discard(self, response: NormalizedResponse) -> None:
        """Remove a recorded interaction (a stream that raised partway) by its response object."""
        with self._lock:
            for index, (_, recorded) in enumerate(self._interactions):
                if recorded is response:
                    del self._interactions[index]
                    del self._interaction_probe_stack[index]
                    # Later interactions move down by one, and so do the positions tool calls point at.
                    self._used = {i - 1 if i > index else i for i in self._used if i != index}
                    self._keys = {}
                    for execution in self._tool_session.recorded if self._tool_session is not None else []:
                        execution.llm_calls = [i - 1 if i > index else i for i in execution.llm_calls if i != index]
                        if execution.step is not None and execution.step >= index:
                            # The step is the last call before the tool ran; without the removed one, that is the call before it.
                            execution.step = execution.step - 1 if execution.step > 0 else None
                    return

    # -- Result construction -------------------------------------------------

    def to_execution_result(self) -> ExecutionResult:
        """Build an :class:`ExecutionResult` from recorded/replayed interactions.

        Step boundary rules:

        * Each LLM interaction produces one step (``source="llm"``).
        * When an interaction happens inside a ``step_probe(name)``
          block, the innermost probe's name is assigned as the step's ``name`` and the step source becomes ``"probe"``.  Multiple LLM calls under the same probe handle are merged into a single step whose ``tool_calls`` / ``tool_results`` are the concatenation.
        * ``step_probe`` blocks that contain no LLM call become
          standalone ``source="probe"`` steps using the pre-computed ``output`` passed to ``step_probe(name, output=...)``.
        """
        result = _build_execution_result(
            interactions=self._interactions,
            probe_stacks=self._interaction_probe_stack,
            probe_events=self._probe_events,
            probe_tool_results=self._probe_tool_results,
            probe_tool_results_meta=self._probe_tool_results_meta,
            duration_ms=self._duration_ms,
        )
        from agentverify.pricing import prices_were_set

        # Priced call by call. A replay is priced only with prices set on purpose, so its cost (and assert_cost) does not depend on whether LiteLLM is installed.
        if self._interactions and (self.mode != CassetteMode.REPLAY or prices_were_set()):
            result.total_cost_usd = _interactions_cost(self._interactions)
        # When each tool call started, from the recording (replay) or this run (record): matched in order, by name and arguments.
        executions = self._recorded_tools if self.mode == CassetteMode.REPLAY else (self._tool_session.recorded if self._tool_session is not None else None)
        if self.mode == CassetteMode.REPLAY and not executions and self._tool_times:
            _add_call_times(result, self._tool_times, by_name=True)
        elif executions:
            patterns = self._sanitize_patterns
            # A cassette's arguments were sanitized when saved (a credential key redacted); compare the calls' the same way, as replay does. This run's are not yet.
            replayed = self.mode == CassetteMode.REPLAY and patterns is not None
            normalize = (lambda a: sanitize_tool_arguments(a, patterns)) if replayed else (lambda a: a)
            _add_call_times(result, executions, normalize)
        return result


def _add_call_times(result: ExecutionResult, executions: list[ToolExecution], normalize: Any = None, by_name: bool = False) -> None:
    """Set ``ToolCall.at`` on the calls of *result* from the recorded tool executions, matched by name and (sanitized) arguments.

    Executions are recorded as calls finish, so among those that match, each call takes the one that started first (calls run in parallel with the same arguments keep their order).
    """
    from agentverify.cassette.tools import plain
    from agentverify.events import _value_time

    normalize = normalize or (lambda a: a)
    used: set[int] = set()
    for step in result.steps:
        for number, call in enumerate(step.tool_calls):
            arguments = normalize(plain(call.arguments))
            # tool_times have no arguments: they match on the name and the step the call followed (the tools ran for real, maybe differently).
            matching = [i for i, e in enumerate(executions) if i not in used and e.name == call.name and ((e.step is None or e.step == step.index) if by_name else arguments in (plain(e.arguments), normalize(plain(e.arguments))))]
            if not matching:
                continue
            times = {i: _value_time(executions[i].at) for i in matching}
            # The earliest start first; executions without a time keep their recorded order, after those with one.
            index = min(matching, key=lambda i: (times[i] is None, times[i].timestamp() if times[i] is not None else 0.0, i))
            used.add(index)
            moment = times[index]
            if moment is not None:
                step.tool_calls[number] = replace(call, at=moment)


def _model_of(request: NormalizedRequest, response: NormalizedResponse) -> str | None:
    """The model a call used: the version it answered with, else the one asked for."""
    answered = response.raw_metadata.get("model")
    return answered if isinstance(answered, str) and answered else (request.model or None)


def priced_call(request: NormalizedRequest, response: NormalizedResponse) -> float | None:
    """What one call cost: priced by the version it answered with, else by the model asked for; ``None`` without a price or without usage (a call that reported none is not free)."""
    from agentverify.pricing import call_cost

    if response.token_usage is None:
        return None
    cost = call_cost(_model_of(request, response), response.token_usage)
    return cost if cost is not None or not request.model else call_cost(request.model, response.token_usage)


def _interactions_cost(interactions: list[tuple[NormalizedRequest, NormalizedResponse]]) -> float | None:
    """What the calls cost, priced one by one; ``None`` when one has no price or reported no usage. No calls cost nothing."""
    total = 0.0
    for request, response in interactions:
        cost = priced_call(request, response)
        if cost is None:
            return None
        total += cost
    return total


def _build_execution_result(
    interactions: list[tuple[NormalizedRequest, NormalizedResponse]],
    probe_stacks: list[list[int]],
    probe_events: list[tuple[str, int, str | None, Any]],
    probe_tool_results: dict[int, list[Any]],
    duration_ms: float | None,
    probe_tool_results_meta: dict[int, list[bool]] | None = None,
    missing_usage_is_unknown: bool = True,
) -> ExecutionResult:
    """Reduce interaction + probe events into an ExecutionResult.

    Shared by :class:`LLMCassetteRecorder` and :class:`MockLLM`. A recorded call with no usage makes the usage it is
    part of unknown (a merged step's, the result's), never a part for the whole; a mock response with no tokens
    given (*missing_usage_is_unknown* False) counts as none.
    """
    from agentverify._step_builder import (
        aggregate_token_usage,
        build_tool_results_meta,
        classify_tool_result_error,
        final_output_from_steps,
        tool_calls_from_response,
    )
    from agentverify.models import Step

    probe_tool_results_meta = probe_tool_results_meta or {}

    # Build probe metadata: handle_id -> (name, output).
    probe_meta: dict[int, dict[str, Any]] = {}
    for kind, handle_id, name, output in probe_events:
        if kind == "enter":
            probe_meta.setdefault(
                handle_id, {"name": name, "output": None, "seen_exit": False}
            )
        elif kind == "exit":
            if handle_id in probe_meta:
                probe_meta[handle_id]["output"] = output
                probe_meta[handle_id]["seen_exit"] = True

    # Group interactions by the innermost probe handle id (or None).
    # Preserve interaction order; a new step is emitted whenever the
    # innermost probe changes.
    steps: list[Step] = []
    # The tool call ids each step's responses made, to find the step that answers them.
    step_call_ids: list[list[str]] = []
    current_probe_id: int | None = None
    current_bucket: dict[str, Any] | None = None

    def flush_bucket() -> None:
        nonlocal current_bucket, current_probe_id
        if current_bucket is None:
            return
        index = len(steps)
        probe_id = current_probe_id
        name = None
        source: Any = "llm"
        extra_tool_results: list[Any] = []
        extra_meta_flags: list[bool] = []
        if probe_id is not None and probe_id in probe_meta:
            name = probe_meta[probe_id]["name"]
            source = "probe"
            extra_tool_results = probe_tool_results.get(probe_id, [])
            extra_meta_flags = probe_tool_results_meta.get(probe_id, [])
        combined_results = current_bucket["tool_results"] + extra_tool_results
        # The bucket's own (interaction-derived) tool_results are always
        # empty here; probe-attached results carry explicit error flags.
        explicit: list[bool | None] = (
            [None] * len(current_bucket["tool_results"]) + list(extra_meta_flags)
        )
        tool_results_meta = build_tool_results_meta(combined_results, explicit)
        step_call_ids.append(current_bucket["call_ids"])
        steps.append(
            Step(
                index=index,
                name=name,
                source=source,
                tool_calls=current_bucket["tool_calls"],
                tool_results=combined_results,
                output=current_bucket["output"],
                duration_ms=current_bucket["duration_ms"],
                token_usage=current_bucket["token_usage"],
                input_context=current_bucket["input_context"],
                tool_results_meta=tool_results_meta,
                model=current_bucket["model"],
            )
        )
        current_bucket = None
        current_probe_id = None

    for i, (request, response) in enumerate(interactions):
        stack = probe_stacks[i] if i < len(probe_stacks) else []
        innermost = stack[-1] if stack else None

        if current_bucket is None:
            current_probe_id = innermost
            current_bucket = {
                "tool_calls": list(tool_calls_from_response(response.tool_calls)),
                "tool_results": [],
                "output": response.content,
                "token_usage": response.token_usage,
                "usage_unknown": response.token_usage is None and missing_usage_is_unknown,
                "input_context": _request_to_context(request),
                "call_ids": _call_ids(response),
                "model": _model_of(request, response),
                "duration_ms": response.elapsed_ms,
            }
        elif innermost == current_probe_id and innermost is not None:
            # Same probe, merge interactions.
            current_bucket["tool_calls"].extend(
                tool_calls_from_response(response.tool_calls)
            )
            current_bucket["call_ids"] += _call_ids(response)
            if response.elapsed_ms is not None:  # a merged step took as long as its calls
                current_bucket["duration_ms"] = (current_bucket["duration_ms"] or 0.0) + response.elapsed_ms
            if response.content is not None:
                current_bucket["output"] = response.content
            # The merged step's usage is known only if every call it merges reported one: a part is never taken for the whole.
            if response.token_usage is None and missing_usage_is_unknown:
                current_bucket["token_usage"] = None
                current_bucket["usage_unknown"] = True
            elif response.token_usage is not None and not current_bucket.get("usage_unknown"):
                existing = current_bucket["token_usage"]
                current_bucket["token_usage"] = response.token_usage if existing is None else existing + response.token_usage  # the cache counts too
        else:
            # Probe changed (or current has no probe): flush and start new.
            flush_bucket()
            current_probe_id = innermost
            current_bucket = {
                "tool_calls": list(tool_calls_from_response(response.tool_calls)),
                "tool_results": [],
                "output": response.content,
                "token_usage": response.token_usage,
                "usage_unknown": response.token_usage is None and missing_usage_is_unknown,
                "input_context": _request_to_context(request),
                "call_ids": _call_ids(response),
                "model": _model_of(request, response),
                "duration_ms": response.elapsed_ms,
            }

    flush_bucket()

    # Emit standalone probe steps for probes that had no LLM interaction.
    used_probe_handles: set[int] = set()
    # Actually we need to track handle_id usage — reconstruct from stacks.
    for stack in probe_stacks:
        for h in stack:
            used_probe_handles.add(h)

    for handle_id, meta in probe_meta.items():
        if not meta["seen_exit"]:
            continue
        if handle_id in used_probe_handles:
            continue
        # Standalone probe step (no LLM call inside).
        step_call_ids.append([])
        standalone_results = list(probe_tool_results.get(handle_id, []))
        standalone_flags = list(probe_tool_results_meta.get(handle_id, []))
        steps.append(
            Step(
                index=len(steps),
                name=meta["name"],
                source="probe",
                tool_calls=[],
                tool_results=standalone_results,
                output=meta["output"],
                tool_results_meta=build_tool_results_meta(
                    standalone_results, standalone_flags
                ),
            )
        )

    # Backfill tool_results from the NEXT step's input_context.  When
    # the cassette layer doesn't have direct access to tool execution
    # results (unlike framework adapters), the next LLM call's input
    # messages carry the previous step's tool output as ``role="tool"``
    # messages.  Lifting those onto the producing step makes data-flow
    # assertions (``assert_step_uses_result_from``) work on cassette
    # replay.
    for i in range(len(steps) - 1):
        producer = steps[i]
        if producer.tool_results:
            continue  # already populated (e.g. by framework adapter)
        if not producer.tool_calls:
            continue  # nothing to correlate with
        consumer_next = _continuation(steps, i, step_call_ids[i] if i < len(step_call_ids) else [])
        if consumer_next.input_context is None:
            continue
        messages = consumer_next.input_context.get("messages")
        if not isinstance(messages, list):  # pragma: no cover — defensive
            continue
        # The request resends the whole conversation, so take only the tool
        # results that answer the latest tool call: the ones after the last
        # model message that made tool calls. Without such a message (a
        # provider shape without one), fall back to all of them.
        start = 0
        for pos, msg in enumerate(messages):
            if _tool_names_in(msg):
                start = pos + 1
        extracted: list[Any] = []
        flags: list[bool | None] = []
        for msg in messages[start:]:
            for content, is_error in _tool_results_in(msg):
                extracted.append(content)
                flags.append(is_error)
        if extracted:
            steps[i] = replace(
                producer, tool_results=extracted, tool_results_meta=build_tool_results_meta(extracted, flags)
            )

    # Re-index steps to be contiguous 0..N-1 in case of out-of-order probe inserts.
    steps = [replace(s, index=i) for i, s in enumerate(steps)]
    # Cassettes carry no agent names; infer them from handoff tool calls.
    steps = attribute_agents([_agent_from_history(s) for s in steps])

    incomplete = missing_usage_is_unknown and any(r.token_usage is None for _, r in interactions)
    result = ExecutionResult(
        steps=steps,
        token_usage=None if incomplete else aggregate_token_usage(steps),
        final_output=final_output_from_steps(steps),
        duration_ms=duration_ms,
    )
    if incomplete:
        result._reported_tokens = sum(r.token_usage.total_tokens for _, r in interactions if r.token_usage is not None)
    return result


def _tool_names_in(message: Any) -> list[str]:
    """Names of the tool calls a model message makes: OpenAI, Anthropic, Bedrock, and Gemini shapes."""
    return [name for name, _ in _tool_calls_in(message)]


def _tool_calls_in(message: Any) -> list[tuple[str, Any]]:
    """The (name, arguments) of the tool calls a model message makes: OpenAI, Anthropic, Bedrock, and Gemini shapes."""
    from agentverify.cassette.sanitize import _as_plain

    # Recording keeps the request's SDK objects; replay loads dicts. Read both the same way.
    message = _as_plain(message)
    if not isinstance(message, dict) or message.get("role") not in ("assistant", "model"):
        return []
    calls: list[tuple[str, Any]] = []
    for tc in message.get("tool_calls") or []:  # OpenAI / LiteLLM
        if isinstance(tc, dict):
            fn = tc.get("function")
            name = fn.get("name") if isinstance(fn, dict) else tc.get("name")
            if isinstance(name, str):
                calls.append((name, fn.get("arguments") if isinstance(fn, dict) else tc.get("arguments")))
    content = message.get("content")
    for block in content if isinstance(content, list) else []:
        block = _as_plain(block)  # SDK content blocks while recording
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_use" and isinstance(block.get("name"), str):  # Anthropic
            calls.append((block["name"], block.get("input")))
        tool_use = block.get("toolUse")  # Bedrock Converse
        if isinstance(tool_use, dict) and isinstance(tool_use.get("name"), str):
            calls.append((tool_use["name"], tool_use.get("input")))
    for part in message.get("parts") or []:  # Gemini
        part = _as_plain(part)
        call = (part.get("function_call") or part.get("functionCall")) if isinstance(part, dict) else None
        call = _as_plain(call)
        if isinstance(call, dict) and isinstance(call.get("name"), str):
            calls.append((call["name"], call.get("args")))
    return calls


# (cassette path, test id, field) for each stale cassette found in this run, for the pytest summary.
_stale_cassettes: list[tuple[str, str | None, str]] = []
# (cassette path, test id) for each cassette that record-missing recorded in this run, for the pytest summary.
_new_cassettes: list[tuple[str, str | None]] = []
# record-stale: cassettes recorded again (path, test id, the places that changed), the (test id, path) of
# cassettes a replay found stale, and the paths to record on the test's next run.
_rerecorded: list[tuple[str, str | None, list[str]]] = []
_found_stale: list[tuple[str | None, str]] = []
_rerecord: set[str] = set()


# How agentverify before 0.7.0 recorded google-genai Content objects: their repr.
_SDK_REPR = re.compile(r"^\s*(parts|role)=")
_EMPTY_SCHEMA = "{}"


def _tool_schemas(request: NormalizedRequest) -> dict[str, str]:
    schemas: dict[str, str] = {}
    for tool in request.tools or []:
        if isinstance(tool, dict) and tool.get("name"):
            # Indented, so a mismatch shows the changed lines of the schema.
            schemas[tool["name"]] = json.dumps(_plain_json(tool.get("parameters")), sort_keys=True, indent=2, default=str)
    return schemas


def _plain_json(value: Any) -> Any:
    from agentverify.cassette.sanitize import _as_plain

    value = _as_plain(value)
    if isinstance(value, dict):
        # Unset fields of SDK schema objects (google-genai Schema) dump as None; a new SDK field must not count as a change.
        return {str(k): _plain_json(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_plain_json(v) for v in value]
    return value


def _texts(content: Any) -> list[str]:
    """The text of a message's content: a string, or the text blocks of a list (no tool results, no images)."""
    from agentverify.cassette.sanitize import _as_plain

    content = _as_plain(content)
    if isinstance(content, str):
        return [content]
    texts: list[str] = []
    for block in content if isinstance(content, list) else []:
        block = _as_plain(block)
        if isinstance(block, str):
            texts.append(block)
        elif isinstance(block, dict) and isinstance(block.get("text"), str) and block.get("type") in (None, "text", "input_text"):
            texts.append(block["text"])
    return texts


def _message_texts(request: NormalizedRequest, roles: tuple[str, ...]) -> list[str]:
    from agentverify.cassette.sanitize import _as_plain

    texts: list[str] = []
    for message in request.messages or []:
        message = _as_plain(message)
        if isinstance(message, dict) and message.get("role") in roles:
            texts += _texts(message.get("content")) + _texts(message.get("parts"))
    return texts


def _system_texts(request: NormalizedRequest) -> list[str]:
    """The system prompt: system / developer messages, and the providers' system parameters."""
    from agentverify.cassette.sanitize import _as_plain

    texts = _message_texts(request, ("system", "developer"))
    for key in _SYSTEM_KEYS:
        value = _as_plain(request.parameters.get(key))
        texts += _texts(value.get("parts")) if isinstance(value, dict) else _texts(value)
    return texts


def _user_texts(request: NormalizedRequest) -> list[str]:
    return _message_texts(request, ("user",))


def _call_ids(response: NormalizedResponse) -> list[str]:
    return [tc["id"] for tc in response.tool_calls or [] if isinstance(tc, dict) and isinstance(tc.get("id"), str)]


def _continuation(steps: list[Any], i: int, call_ids: list[str]) -> Any:
    """The step that continues step *i*'s conversation: the next one whose history extends it, and carries its tool call ids.

    Concurrent agents interleave their calls, so the next step may belong to another conversation, even one that started the same way. Without a match (a history the framework trims), the next step.
    """
    history = (steps[i].input_context or {}).get("messages")
    if isinstance(history, list) and history:
        prefix = json.dumps(_plain_json(history), sort_keys=True, default=str)
        for later in steps[i + 1 :]:
            messages = (later.input_context or {}).get("messages")
            if isinstance(messages, list) and len(messages) > len(history):
                text = json.dumps(_plain_json(messages), sort_keys=True, default=str)
                if json.dumps(_plain_json(messages[: len(history)]), sort_keys=True, default=str) == prefix and all(
                    json.dumps(call_id) in text for call_id in call_ids
                ):
                    return later
    return steps[i + 1]


def _block_text(content: Any) -> Any:
    """The text of a list of text blocks (Anthropic, Bedrock); a lone JSON block's value; anything else as it is."""
    from agentverify.cassette.sanitize import _as_plain

    if not isinstance(content, list):
        return content
    blocks = [_as_plain(b) for b in content]
    if blocks and all(isinstance(b, dict) and isinstance(b.get("text"), str) for b in blocks):
        return "".join(b["text"] for b in blocks)
    if len(blocks) == 1 and isinstance(blocks[0], dict) and "json" in blocks[0]:
        return blocks[0]["json"]
    return blocks


def _tool_results_in(message: Any) -> list[tuple[Any, bool | None]]:
    """The tool results a request message carries, with their error flags: OpenAI, Anthropic, Bedrock, and Gemini shapes."""
    from agentverify.cassette.sanitize import _as_plain

    message = _as_plain(message)
    if not isinstance(message, dict):
        return []
    if message.get("role") == "tool":  # OpenAI / LiteLLM
        return [(message.get("content"), None)]
    results: list[tuple[Any, bool | None]] = []
    content = message.get("content")
    for block in content if isinstance(content, list) else []:
        block = _as_plain(block)
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_result":  # Anthropic
            is_error = block.get("is_error")
            results.append((_block_text(block.get("content")), is_error if isinstance(is_error, bool) else None))
        tool_result = _as_plain(block.get("toolResult"))  # Bedrock Converse
        if isinstance(tool_result, dict):
            status = tool_result.get("status")
            results.append((_block_text(tool_result.get("content")), None if status is None else status == "error"))
    for part in message.get("parts") or []:  # Gemini
        part = _as_plain(part)
        response = (part.get("function_response") or part.get("functionResponse")) if isinstance(part, dict) else None
        response = _as_plain(response)
        if isinstance(response, dict):
            results.append((response.get("response"), None))
    return results


def _agent_from_history(step: Step) -> Step:
    """Name the step's agent after the last handoff in its input history.

    The request resends the conversation, including handoffs the framework writes without an LLM call (langgraph-supervisor's ``transfer_back_to_supervisor``), so the last handoff there names the agent making this call. A user message after it starts a new turn, which the history does not say who answers; the previous step's handoff decides then (Google ADK).
    """
    from agentverify.cassette.sanitize import _as_plain

    if step.agent is not None or not step.input_context:
        return step
    messages = step.input_context.get("messages")
    agent = None
    for message in messages if isinstance(messages, list) else []:
        plain = _as_plain(message)
        if isinstance(plain, dict) and plain.get("role") == "user" and (_texts(plain.get("content")) or _texts(plain.get("parts"))):
            agent = None
            continue
        # Only the first handoff in a message takes effect (see first_handoff).
        target = next((t for t in (handoff_target(name, args) for name, args in _tool_calls_in(message)) if t is not None), None)
        if target is not None:
            agent = target
    return step if agent is None else replace(step, agent=agent)
