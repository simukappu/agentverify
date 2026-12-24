"""pytest fixtures for agentverify.

Provides the ``cassette`` fixture for LLM cassette recording and replay.
"""

from __future__ import annotations

import tempfile
import uuid
import warnings
from datetime import timedelta
from pathlib import Path
from typing import Any, Union

import pytest

from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder, OnMissingRequest
from agentverify.cassette.sanitize import SanitizePattern

STALE_PROPERTY = "agentverify_stale_cassettes"
NEW_PROPERTY = "agentverify_new_cassettes"
REREC_PROPERTY = "agentverify_rerecorded_cassettes"

#: Sentinel value to distinguish "caller didn't pass mode" from "caller
#: explicitly passed CassetteMode.AUTO".
_MODE_NOT_SET = object()


def _function(path: Any) -> Any:
    """A check that calls the function a ``module:function`` setting names, imported at the first write (a replay never imports it); None for no setting."""
    if not path or not str(path).strip():
        return None
    module, _, name = (part.strip() for part in str(path).partition(":"))
    if not module or not name:
        raise ValueError(f"agentverify_before_write must be module:function, got {path!r}")
    def check(document: Any) -> None:
        key = f"{module}:{name}"
        if key not in _CHECKS:
            import importlib

            try:
                _CHECKS[key] = getattr(importlib.import_module(module), name)
            except (ImportError, AttributeError) as error:
                raise ValueError(f"agentverify_before_write = {path!r}: {error}") from error
        _CHECKS[key](document)

    return check


#: The agentverify_before_write functions imported so far, by module:function.
_CHECKS: dict[str, Any] = {}


def _ini(config, name: str):  # type: ignore[no-untyped-def]
    """An ini setting the plugin registers, or None when the plugin is not loaded (``-p no:agentverify`` with the fixture imported)."""
    try:
        return config.getini(name) or None
    except ValueError:
        return None


@pytest.fixture
def cassette(request):
    """Factory fixture that creates :class:`LLMCassetteRecorder` instances.

    Usage::

        def test_agent(cassette):
            with cassette("my_test.yaml", provider="openai") as rec:
                # agent code that calls the LLM
                ...
            result = rec.to_execution_result()

    The cassette mode is resolved in the following priority order:

    1. ``mode`` argument passed to the factory call (highest priority)
    2. ``--cassette-mode`` pytest CLI option
    3. ``CassetteMode.AUTO`` (default)

    By default the cassette file is stored in a ``cassettes/`` directory next to the test file.  Override with the *cassette_dir* parameter.
    """
    from agentverify.cassette.recorder import _new_cassettes, _rerecorded, _stale_cassettes

    def _report_stale() -> None:
        # The test's stale and newly recorded cassettes travel on its report, so the summary lists them under pytest-xdist too.
        for entries, name in ((_stale_cassettes, STALE_PROPERTY), (_new_cassettes, NEW_PROPERTY), (_rerecorded, REREC_PROPERTY)):
            mine = [entry for entry in entries if entry[1] == request.node.nodeid]
            if mine:
                entries[:] = [entry for entry in entries if entry[1] != request.node.nodeid]
                request.node.user_properties.append((name, mine))

    request.addfinalizer(_report_stale)

    def _cassette(
        name: str,
        mode: Union[str, CassetteMode, object] = _MODE_NOT_SET,
        provider: str = "openai",
        cassette_dir: Union[str, Path, None] = None,
        on_missing: Union[str, OnMissingRequest] = OnMissingRequest.ERROR,
        match_requests: Union[bool, None] = None,
        sanitize: Union[bool, list[SanitizePattern]] = True,
        replay_tools: bool = True,
        match_ignore: Union[list[str], None] = None,
        max_age: Union[str, timedelta, None, object] = _MODE_NOT_SET,
        on_expired: Union[str, None] = None,
        drift: Union[str, None] = None,
        drift_ignore: Union[list[str], None] = None,
        tool_mutations: Union[list, None] = None,
        before_write: Any = _MODE_NOT_SET,
    ) -> LLMCassetteRecorder:
        # Resolve mode: explicit arg > CLI option > default AUTO
        if mode is _MODE_NOT_SET:
            cli_mode = request.config.getoption("--cassette-mode", default=None)
            if cli_mode is not None:
                mode = CassetteMode(cli_mode)
            else:
                mode = CassetteMode.AUTO
        elif isinstance(mode, str):
            mode = CassetteMode(mode)

        if isinstance(on_missing, str):
            on_missing = OnMissingRequest(on_missing)

        # Resolve match_requests: explicit arg > CLI option > default True
        if match_requests is None:
            no_match = request.config.getoption(
                "--no-cassette-match-requests", default=False
            )
            match_requests = not no_match

        # Resolve the expiry: explicit arg > --cassette-max-age > the agentverify_cassette_max_age ini setting
        if max_age is _MODE_NOT_SET:
            max_age = request.config.getoption("--cassette-max-age", default=None) or _ini(request.config, "agentverify_cassette_max_age")
        if on_expired is None:
            on_expired = request.config.getoption("--cassette-expired", default=None) or "error"
        # Resolve drift: explicit arg > --cassette-drift > the agentverify_cassette_drift ini setting > off
        if drift is None:
            drift = request.config.getoption("--cassette-drift", default=None) or _ini(request.config, "agentverify_cassette_drift") or "off"

        # Resolve the write check: explicit arg (None: no check) > the agentverify_before_write ini setting (module:function)
        if before_write is _MODE_NOT_SET:
            before_write = _function(_ini(request.config, "agentverify_before_write"))

        if cassette_dir is None:
            # Resolve relative to the test file location
            test_file = Path(str(request.fspath))
            cassette_dir = test_file.parent / "cassettes"
        else:
            cassette_dir = Path(cassette_dir)
        cassette_path = cassette_dir / name

        from agentverify.live import current_run, live_settings, sample_path

        if live_settings(request.node) is not None:
            # A live run: call the real model and tools. Saved only as a sample (--agentverify-samples), never over the cassette.
            run = current_run()
            samples = request.config.getoption("--agentverify-samples", default=None)
            if samples is not None and run is not None:
                live_path, live_mode = sample_path(samples, cassette_path, Path(str(request.fspath)), request.node.name, request.config.rootpath, run.number), CassetteMode.RECORD
                live_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                live_path, live_mode = Path(tempfile.gettempdir()) / "agentverify-live" / f"{uuid.uuid4().hex}-{name}", CassetteMode.AUTO
            live = LLMCassetteRecorder(
                cassette_path=live_path,
                mode=live_mode,
                provider=provider,
                on_missing=on_missing,
                sanitize=sanitize,
                replay_tools=replay_tools,
                tool_mutations=tool_mutations,
                before_write=before_write,
            )
            live.test_id = request.node.nodeid
            if run is not None:
                if live_mode == CassetteMode.RECORD:
                    live.sample = {"run": run.number, "test": request.node.nodeid}
                run.recorders.append(live)
            return live
        cassette_dir.mkdir(parents=True, exist_ok=True)

        recorder = LLMCassetteRecorder(
            cassette_path=cassette_path,
            mode=mode,
            provider=provider,
            on_missing=on_missing,
            match_requests=match_requests,
            sanitize=sanitize,
            replay_tools=replay_tools,
            match_ignore=match_ignore,
            max_age=max_age,  # type: ignore[arg-type]
            on_expired=on_expired,
            drift=drift,
            drift_ignore=drift_ignore,
            tool_mutations=tool_mutations,
            before_write=before_write,
        )
        recorder.test_id = request.node.nodeid
        if getattr(recorder, "_auto_passthrough", False):
            # AUTO with no cassette file calls the real API and saves nothing: say so, since it can spend provider credits.
            warnings.warn(
                f"no cassette at {cassette_path}: its calls go to the real API, which may spend provider credits, and nothing is saved. "
                "Record it with --cassette-mode=record, or run with --cassette-mode=replay (as in CI) to fail instead.",
                UserWarning,
                stacklevel=2,
            )
        return recorder

    return _cassette
