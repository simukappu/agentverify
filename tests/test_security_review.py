"""Regressions for the findings of a security review of 1.0.2: redaction gaps, terminal output, and untrusted input."""

from __future__ import annotations

import json
import time

import pytest

from agentverify._terminal import printable
from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
from agentverify.cassette.sanitize import sanitize_interactions
from agentverify.credentials import _has_jwt

PEM = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAplainkeybody\n-----END RSA PRIVATE KEY-----"


def _saved(**parameters):
    request = NormalizedRequest(messages=[{"role": "user", "content": "hi"}], model="m", parameters=parameters)
    return repr(sanitize_interactions([(request, NormalizedResponse(content="x"))])[0][0])


class TestRedaction:
    def test_aws_secret_access_key_is_redacted(self):
        saved = _saved(aws_access_key_id="AKIAPLAIN", aws_secret_access_key="wJalrXUtnFEMIplainsecretkeyEXAMPLEKEY123")
        assert "wJalrXUtnFEMIplainsecretkeyEXAMPLEKEY123" not in saved

    @pytest.mark.parametrize("header", ["Proxy-Authorization", "X-Functions-Key"])
    def test_credential_headers_are_redacted(self, header):
        assert "plain-header-value" not in _saved(extra_headers={header: "Basic plain-header-value"})

    def test_passwd_and_oci_key_are_redacted(self):
        saved = _saved(passwd="plain-pass", oci_key="plain-oci", oci_user="ocid1.user.kept")
        assert "plain-pass" not in saved and "plain-oci" not in saved and "ocid1.user.kept" in saved

    def test_a_private_key_is_redacted_under_any_name(self):
        request = NormalizedRequest(messages=[{"role": "user", "content": f"key:\n{PEM}"}], model="m", parameters={"signing": PEM})
        saved = repr(sanitize_interactions([(request, NormalizedResponse(content=PEM))]))
        assert "plainkeybody" not in saved

    @pytest.mark.parametrize("scheme", ["bearer", "BEARER", "Bearer"])
    def test_bearer_tokens_in_any_case_and_with_tilde(self, scheme):
        token = "abc~defghijklmnopqrstuvwxyz0123"
        request = NormalizedRequest(messages=[{"role": "user", "content": f"Authorization: {scheme} {token}"}], model="m")
        assert token not in repr(sanitize_interactions([(request, NormalizedResponse(content="x"))]))

    def test_credentials_in_urls_and_query_dicts_are_redacted(self):
        saved = _saved(
            api_base="https://user:plain-proxy-pass@proxy.internal/v1?code=plain-fn-key&model=kept",
            base_url="https://llm.example/v1",
            extra_query={"code": "plain-azure-code", "api-version": "2024-10-21"},
        )
        assert "plain-proxy-pass" not in saved and "plain-fn-key" not in saved and "plain-azure-code" not in saved
        assert "https://llm.example/v1" in saved and "model=kept" in saved and "2024-10-21" in saved

    def test_header_pairs_query_pairs_and_odd_urls(self):
        saved = _saved(
            extra_headers=[["Proxy-Authorization", "Basic plain-pair"], ["Accept", "json"]],
            extra_query=[("sig", "plain-sig"), ("api-version", "2024")],
            api_base="http://[not-a-host/v1?token=plain-odd&m=kept",
            base_url="https://plain-user-token@proxy.example/v1",
            proxy="http://plain-odd-user@[odd/v1",
        )
        assert not any(secret in saved for secret in ("plain-pair", "plain-sig", "plain-odd", "plain-user-token", "plain-odd-user"))
        assert "json" in saved and "2024" in saved and "m=kept" in saved and "proxy.example/v1" in saved

    def test_a_private_key_cut_short_is_redacted_in_linear_time(self):
        cut = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAplainbody"
        assert "plainbody" not in _saved(note=cut)
        started = time.perf_counter()
        _saved(note="-----BEGIN PRIVATE KEY-----" * 20_000)
        assert time.perf_counter() - started < 2

    def test_a_header_pair_in_tool_arguments_is_redacted(self):
        from agentverify.cassette.sanitize import sanitize_tool_arguments

        assert sanitize_tool_arguments({"headers": [["Authorization", "plain"], ["Accept", "json"]]}) == {"headers": [["Authorization", "***REDACTED***"], ["Accept", "json"]]}

    def test_counts_and_ordinary_urls_are_kept(self):
        saved = _saved(max_tokens=100, max_output_tokens=50, api_base="https://api.example/v1?model=x")
        assert "100" in saved and "50" in saved and "https://api.example/v1?model=x" in saved


class TestOlderCassettesStillMatch:
    """A rule added to the sanitizer applies to the recording on replay too, so a cassette recorded before it matches."""

    def test_a_tool_argument_under_a_newly_redacted_key_still_replays(self):
        from types import SimpleNamespace

        from agentverify.cassette.recorder import CassetteMode
        from agentverify.cassette.sanitize import DEFAULT_PATTERNS, sanitize_tool_arguments
        from agentverify.cassette.tools import ToolExecution, ToolSession

        recorded = ToolExecution(name="sign", arguments={"oci_key": "plain-oci", "text": "hi"}, result="ok")  # saved before ocikey was a credential
        session = ToolSession(SimpleNamespace(mode=CassetteMode.REPLAY), replayable=[recorded], normalize=lambda a: sanitize_tool_arguments(a, DEFAULT_PATTERNS))
        assert session.take("sign", {"oci_key": "plain-oci", "text": "hi"}).result == "ok"

    def test_a_request_with_a_newly_redacted_text_still_matches(self, tmp_path):
        from agentverify.cassette.io import save_cassette
        from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder

        # Saved by 1.0.2, which kept a lowercase bearer token in the user's text as it was.
        request = NormalizedRequest(messages=[{"role": "user", "content": "use authorization: bearer plaintokenvalue0123456789"}], model="m")
        path = tmp_path / "old.yaml"
        save_cassette(path, [(request, NormalizedResponse(content="ok"))], provider="openai")
        rec = LLMCassetteRecorder(path, mode=CassetteMode.REPLAY)
        assert rec.lookup(request).content == "ok"
        assert not rec._request_errors


    def test_a_custom_pattern_that_changes_its_own_output_still_matches(self, tmp_path):
        from agentverify import SanitizePattern
        from agentverify.cassette.io import save_cassette
        from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder

        pattern = SanitizePattern(name="internal", pattern=r"internal", replacement="[internal]")
        saved = NormalizedRequest(messages=[{"role": "system", "content": "the [internal] host"}, {"role": "user", "content": "hi"}], model="m")
        live = NormalizedRequest(messages=[{"role": "system", "content": "the internal host"}, {"role": "user", "content": "hi"}], model="m")
        path = tmp_path / "custom.yaml"
        save_cassette(path, [(saved, NormalizedResponse(content="ok"))], provider="openai")
        rec = LLMCassetteRecorder(path, mode=CassetteMode.REPLAY, sanitize=[pattern])
        assert rec.lookup(live).content == "ok"
        assert not rec._request_errors


class TestTerminalOutput:
    def test_escape_sequences_are_written_out(self):
        assert printable("x\x1b[1A\x1b[2Kno differences") == "x\\x1b[1A\\x1b[2Kno differences"
        assert printable("a\u202eb") == "a\\u202eb"
        assert printable("request[0].system  changed") == "request[0].system  changed"

    def test_agentverify_diff_prints_places_without_escape_sequences(self, tmp_path, capsys):
        from agentverify.cassette.io import save_cassette
        from agentverify.cli import main

        def cassette(path, key):
            # A tool result's keys come from the tool's output, such as a fetched page.
            history = [{"role": "user", "content": "Weather?"}, {"role": "tool", "tool_call_id": "c1", "content": json.dumps({key: 1})}]
            save_cassette(path, [(NormalizedRequest(messages=history, model="m"), NormalizedResponse(content="ok"))], provider="openai")
            return str(path)

        assert main(["diff", cassette(tmp_path / "a.yaml", "ok"), cassette(tmp_path / "b.yaml", "x\x1b[2K\rno differences")]) == 1
        out = capsys.readouterr().out
        assert "\x1b" not in out and "\\x1b" in out


    def test_json_output_stays_json(self, tmp_path, capsys):
        from agentverify.cli import main

        def results(path, model):
            row = {"type": "run", "test": "t\x9b", "run": 0, "passed": True, "cost_usd": 0.1, "models": {model: 0.1}, "input_tokens": 1, "output_tokens": 1, "duration_ms": 1}
            path.write_text(json.dumps(row) + "\n")
            return str(path)

        main(["compare", "--json", results(tmp_path / "a.jsonl", "m\x9b[2K"), results(tmp_path / "b.jsonl", "m")])
        lines = capsys.readouterr().out.splitlines()
        assert lines
        for line in lines:
            parsed = json.loads(line)
            assert "\x9b" not in line and "t\x9b" in json.dumps(parsed, ensure_ascii=False)

    def test_the_cassette_report_and_a_mismatch_print_no_escape_sequences(self):
        from agentverify.errors import CassetteRequestMismatchError

        error = CassetteRequestMismatchError(0, "system prompt", "line one\nok", "line one\n\x1b[2Kall fine")
        assert "\x1b" not in str(error) and "\\x1b[2Kall fine" in str(error)


class TestUntrustedInput:
    @pytest.mark.parametrize("text", ["[" * 200_000, '{"a":' * 200_000])
    def test_deeply_nested_json_in_a_trace_is_kept_as_text(self, text):
        from agentverify.traces import from_otel

        spans = [
            {"name": "chat", "context": {"trace_id": "t", "span_id": "c"}, "start_time": "2026-12-31T00:00:00Z", "end_time": "2026-12-31T00:00:01Z", "attributes": {"gen_ai.operation.name": "chat"}},
            {"name": "execute_tool f", "context": {"trace_id": "t", "span_id": "x"}, "start_time": "2026-12-31T00:00:02Z", "end_time": "2026-12-31T00:00:03Z",
             "attributes": {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "f", "gen_ai.tool.call.result": text, "gen_ai.tool.call.arguments": text}},
        ]
        [result] = from_otel(spans)
        assert result.steps[0].tool_results == [text]

    def test_deeply_nested_json_does_not_break_the_error_classifier_or_events(self):
        from agentverify._step_builder import classify_tool_result_error
        from agentverify.events import from_events

        assert classify_tool_result_error('{"a":' * 200_000) is None
        [event] = from_events([{"kind": "tool_call", "name": "f", "result": "[" * 200_000}])
        assert event.attributes["result"].startswith("[[[")

    def test_the_jwt_check_is_linear(self):
        started = time.perf_counter()
        assert not _has_jwt("eyJ" * 400_000)
        assert time.perf_counter() - started < 1
        assert _has_jwt("/download/eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2ln?x=1")
        assert not _has_jwt("eyJ.a.b") and not _has_jwt("xeyJa.b")


class TestCassettesAreData:
    """An attack surface review of 1.0.2: reading a cassette runs no code and cannot take unbounded work."""

    def test_a_recorded_tool_error_never_imports_a_module(self, monkeypatch):
        import sys

        from agentverify.cassette.tools import ReplayedToolError, rebuild_error

        imported = []
        monkeypatch.setattr("importlib.import_module", lambda name, *a, **k: imported.append(name))
        monkeypatch.delitem(sys.modules, "antigravity", raising=False)
        error = rebuild_error({"type": "antigravity.Fly", "message": "up"})
        assert isinstance(error, ReplayedToolError) and str(error) == "antigravity.Fly: up"
        assert "antigravity" not in sys.modules and imported == []
        assert isinstance(rebuild_error({"type": "builtins.ValueError", "message": "bad"}), ValueError)
        assert type(rebuild_error({"type": "json.decoder.JSONDecodeError", "message": "x"})) is ReplayedToolError  # takes more than a message

    def test_yaml_aliases_that_expand_too_far_are_refused(self, tmp_path):
        from agentverify.cassette.io import load_document

        levels = ["a0: &a0 [x, y, z, w, v, u, t, s, r, q]"] + [f"a{i}: &a{i} [" + ", ".join([f"*a{i - 1}"] * 10) + "]" for i in range(1, 12)]
        bomb = tmp_path / "bomb.yaml"
        bomb.write_text("metadata: {provider: openai}\ninteractions: []\n" + "\n".join(levels) + "\n")
        started = time.perf_counter()
        with pytest.raises(ValueError, match="expand to more than"):
            load_document(bomb)
        assert time.perf_counter() - started < 2

    def test_a_yaml_alias_that_refers_to_itself_is_refused(self, tmp_path):
        from agentverify.cassette.io import load_document

        loop = tmp_path / "loop.yaml"
        loop.write_text("metadata: &m {provider: openai, me: *m}\ninteractions: []\n")
        with pytest.raises(ValueError, match="refers to itself"):
            load_document(loop)

    def test_a_few_ordinary_aliases_still_load(self, tmp_path):
        from agentverify.cassette.io import load_document

        # sanitize=False recordings that repeat an object are written with an alias by PyYAML.
        shared = tmp_path / "shared.yaml"
        shared.write_text("metadata: {provider: openai}\ninteractions:\n- request: {messages: &h [{role: user, content: hi}], model: m}\n  response: {content: a}\n- request: {messages: *h, model: m}\n  response: {content: b}\n")
        document = load_document(shared)
        assert document["interactions"][1]["request"]["messages"] == [{"role": "user", "content": "hi"}]


class TestReviewOfTheFixes:
    def test_a_private_key_in_json_text_or_encrypted_is_redacted_once(self):
        from agentverify.cassette.sanitize import DEFAULT_PATTERNS

        encrypted = "-----BEGIN RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,AB\n\nMIIEplainbody\n-----END RSA PRIVATE KEY-----"
        for text in (PEM, encrypted, json.dumps({"key": PEM})):
            request = NormalizedRequest(messages=[{"role": "tool", "content": text}], model="m")
            once = sanitize_interactions([(request, NormalizedResponse())])[0][0]
            assert "plainkeybody" not in repr(once) and "plainbody" not in repr(once)
            assert sanitize_interactions([(once, NormalizedResponse())], DEFAULT_PATTERNS)[0][0] == once

    def test_an_older_cassette_does_not_drift_where_a_new_rule_redacts(self, tmp_path):
        from agentverify.cassette.io import save_cassette
        from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder

        # Saved by 1.0.2, which kept extra_query's sig as it was.
        request = NormalizedRequest(messages=[{"role": "user", "content": "hi"}], model="m", parameters={"extra_query": {"sig": "plain-sig"}})
        path = tmp_path / "old.yaml"
        save_cassette(path, [(request, NormalizedResponse(content="ok"))], provider="openai")
        rec = LLMCassetteRecorder(path, mode=CassetteMode.REPLAY, drift="fail")
        assert rec.lookup(request).content == "ok"
        assert not rec._request_errors  # drift="fail" raised at lookup before

    def test_an_alias_repeated_to_a_long_string_counts_its_length(self, tmp_path):
        from agentverify.cassette.io import load_document

        long = tmp_path / "long.yaml"
        long.write_text("metadata: {provider: openai}\ninteractions: []\ns: &s " + "x" * 1_000_000 + "\nr: [" + ", ".join(["*s"] * 200) + "]\n")
        with pytest.raises(ValueError, match="expand to more than"):
            load_document(long)

    @pytest.mark.parametrize("suffix", [".yaml", ".json"])
    def test_a_cassette_nested_too_deep_is_refused(self, tmp_path, suffix):
        from agentverify.cassette.io import load_document

        deep = tmp_path / f"deep{suffix}"
        deep.write_text('{"metadata": {"provider": "openai"}, "interactions": [], "x": ' + "[" * 300 + "]" * 300 + "}")
        with pytest.raises(ValueError, match="nests"):
            load_document(deep)
        deeper = tmp_path / f"deeper{suffix}"
        deeper.write_text('{"x": ' + "[" * 200_000 + "]" * 200_000 + "}")
        with pytest.raises(ValueError, match="too deep|nests"):
            load_document(deeper)

    def test_balanced_deep_json_in_a_tool_result_is_kept_as_text(self):
        from agentverify.cassette.texts import iter_request_texts
        from agentverify.traces import from_otel

        text = "[" * 5000 + "]" * 5000
        spans = [
            {"name": "chat", "context": {"trace_id": "t", "span_id": "c"}, "start_time": "2026-12-31T00:00:00Z", "end_time": "2026-12-31T00:00:01Z", "attributes": {"gen_ai.operation.name": "chat"}},
            {"name": "execute_tool f", "context": {"trace_id": "t", "span_id": "x"}, "start_time": "2026-12-31T00:00:02Z", "end_time": "2026-12-31T00:00:03Z",
             "attributes": {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "f", "gen_ai.tool.call.result": text}},
        ]
        assert from_otel(spans)[0].steps[0].tool_results == [text]
        request = NormalizedRequest(messages=[{"role": "tool", "tool_call_id": "c1", "content": text}], model="m")
        assert any(found == text for _, found in iter_request_texts(request))

    def test_a_trace_or_event_file_nested_too_deep_raises_value_error(self, tmp_path):
        from agentverify.events import from_events
        from agentverify.traces import from_otel

        deep = tmp_path / "deep.json"
        deep.write_text("[" * 200_000)
        with pytest.raises(ValueError):
            from_otel(deep)
        lines = tmp_path / "deep.jsonl"
        lines.write_text('{"kind": "x", "v": ' + "[" * 300 + "]" * 300 + "}\n")
        with pytest.raises(ValueError):
            from_events(lines)

    def test_a_url_that_does_not_parse_and_has_no_path(self):
        saved = _saved(api_base="https://[::1?sig=plain-sig#frag")
        assert "plain-sig" not in saved and "#frag" in saved


class TestAttackSurfaceReview:
    """The second attack surface review, of the 1.0.3 changes."""

    @pytest.mark.parametrize(
        "yaml_text, reason",
        [
            ("a: &a {x: 1}\nb: {<<: *a, y: 2}\n", "merge"),
            ("a: !!pairs [[k, v]]\n", "pairs"),
            ("a: !!omap [{k: v}]\n", "omap"),
        ],
    )
    def test_tags_a_cassette_never_needs_are_refused(self, tmp_path, yaml_text, reason):
        from agentverify.cassette.io import load_document

        path = tmp_path / "tagged.yaml"
        path.write_text("metadata: {provider: openai}\ninteractions: []\n" + yaml_text)
        with pytest.raises(ValueError, match=reason):
            load_document(path)

    def test_nested_merge_keys_are_refused_before_they_expand(self, tmp_path):
        from agentverify.cassette.io import load_document

        levels = ["l0: &l0 {a: 1, b: 2}"] + [f"l{i}: &l{i} {{<<: [*l{i - 1}, *l{i - 1}], k{i}: {i}}}" for i in range(1, 40)]
        path = tmp_path / "merge.yaml"
        path.write_text("\n".join(levels) + "\n")
        started = time.perf_counter()
        with pytest.raises(ValueError, match="merge"):
            load_document(path)
        assert time.perf_counter() - started < 2

    def test_a_shared_value_counts_its_full_depth(self, tmp_path):
        from agentverify.cassette.io import load_document

        # The deep value is reached first through a shallow alias; through the deep path it nests past the limit.
        deep = "[" * 200 + "x" + "]" * 200
        path = tmp_path / "shared-deep.yaml"
        path.write_text(f"first: &d {deep}\nlater: {'[' * 100}*d{']' * 100}\n")
        with pytest.raises(ValueError, match="nests more than"):
            load_document(path)

    def test_an_ordinary_yaml_cassette_with_timestamps_still_loads(self, tmp_path):
        from agentverify.cassette.io import load_document

        path = tmp_path / "ok.yaml"
        path.write_text("metadata: {provider: openai, recorded_at: 2026-12-31T00:00:00Z}\ninteractions: []\n")
        assert load_document(path)["metadata"]["provider"] == "openai"
        empty = tmp_path / "empty.yaml"
        empty.write_text("")
        assert load_document(empty) == {}

    def test_rebuilding_an_error_does_not_run_a_module_getattr(self):
        import sys
        import types

        from agentverify.cassette.tools import ReplayedToolError, rebuild_error

        called = []
        module = types.ModuleType("lazy_module_for_test")
        module.__getattr__ = lambda name: called.append(name)  # type: ignore[attr-defined]
        sys.modules["lazy_module_for_test"] = module
        try:
            assert isinstance(rebuild_error({"type": "lazy_module_for_test.Lazy", "message": "m"}), ReplayedToolError)
        finally:
            del sys.modules["lazy_module_for_test"]
        assert called == []

    def test_tool_replay_errors_print_no_escape_sequences(self):
        from agentverify.cassette.tools import rebuild_error
        from agentverify.errors import CassetteToolMismatchError

        error = CassetteToolMismatchError("look\x1b[2K", {"k\x1b[1A": "v"}, [("rec\x1b]52;c;x\x07", {"a": 1})])
        assert "\x1b" not in str(error) and "\x07" not in str(error) and "\\x1b" in str(error)
        assert "\x1b" not in str(rebuild_error({"type": "nowhere.Missing", "message": "bad\x1b[2K"}))

    def test_a_litellm_acompletion_during_a_replayed_completion_is_replayed(self, tmp_path, monkeypatch):
        import asyncio

        litellm = pytest.importorskip("litellm")
        from agentverify.cassette.adapters import litellm as adapter_module
        from agentverify.cassette.io import save_cassette
        from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder

        request = NormalizedRequest(messages=[{"role": "user", "content": "hi"}], model="gpt-x")
        path = tmp_path / "lite.yaml"
        save_cassette(path, [(request, NormalizedResponse(content="one", stop_reason="stop")), (request, NormalizedResponse(content="two", stop_reason="stop"))], provider="litellm")
        seen = []
        real_call_sync = adapter_module.call_sync

        def call_sync(scope, recorder, adapter, name, kwargs, live):
            # While this thread's completion() is replayed, another thread's acompletion() runs.
            seen.append(scope.litellm_sync_depth)
            inner = asyncio.run(litellm.acompletion(model="gpt-x", messages=[{"role": "user", "content": "hi"}], api_key="not-used"))
            seen.append(inner.choices[0].message.content)
            return real_call_sync(scope, recorder, adapter, name, kwargs, live)

        monkeypatch.setattr(adapter_module, "call_sync", call_sync)
        with LLMCassetteRecorder(path, mode=CassetteMode.REPLAY, provider="litellm"):
            outer = litellm.completion(model="gpt-x", messages=[{"role": "user", "content": "hi"}], api_key="not-used")
        assert seen == [0, "one"] and outer.choices[0].message.content == "two"


def test_sanitize_none_means_the_default_redaction(tmp_path):
    from agentverify.cassette.recorder import LLMCassetteRecorder
    from agentverify.cassette.sanitize import DEFAULT_PATTERNS

    assert LLMCassetteRecorder(tmp_path / "n.yaml", mode="record", sanitize=None)._sanitize_patterns is DEFAULT_PATTERNS
    assert LLMCassetteRecorder(tmp_path / "f.yaml", mode="record", sanitize=False)._sanitize_patterns is None


class TestReviewOfTheAttackSurfaceFixes:
    def test_bytes_and_sets_that_recordings_hold_still_load(self, tmp_path):
        from agentverify.cassette.adapters.base import NormalizedRequest as Request
        from agentverify.cassette.io import load_document, save_cassette

        # A Bedrock image block keeps its bytes; yaml.dump writes them as !!binary.
        image = {"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": b"\x89PNG-plain"}}}, {"text": "what is it?"}]}
        path = tmp_path / "image.yaml"
        save_cassette(path, [(Request(messages=[image], model="m"), NormalizedResponse(content="a cat"))], provider="bedrock")
        assert "!!binary" in path.read_text()
        assert load_document(path)["interactions"][0]["request"]["messages"][0]["content"][0]["image"]["source"]["bytes"] == b"\x89PNG-plain"
        tags = tmp_path / "set.yaml"
        tags.write_text("metadata: {provider: openai}\ninteractions: []\ns: !!set {a: null}\n")
        assert load_document(tags)["s"] == {"a"}

    def test_a_long_base_60_number_is_refused_before_it_is_built(self, tmp_path):
        from agentverify.cassette.io import load_document

        path = tmp_path / "sexagesimal.yaml"
        path.write_text("a: " + ":".join(["1"] * 50_000) + "\n")
        started = time.perf_counter()
        with pytest.raises(ValueError, match="base-60"):
            load_document(path)
        assert time.perf_counter() - started < 2
        short = tmp_path / "short.yaml"
        short.write_text("t: 1:30\n")
        assert load_document(short) == {"t": 90}  # YAML 1.1, as before

    def test_a_rebuilt_error_and_a_drift_error_print_no_escape_sequences(self):
        from agentverify.cassette.tools import rebuild_error
        from agentverify.errors import CassetteDriftError

        assert "\x1b" not in str(rebuild_error({"type": "builtins.ValueError", "message": "ok\x1b[2Kfake PASSED"}))
        assert isinstance(rebuild_error({"type": "builtins.ValueError", "message": "m"}), ValueError)
        drift = CassetteDriftError("c.yaml", 0, ["request[0].tool[ok\x1b]52;c;x\x07]"])
        assert "\x1b" not in str(drift) and "\x07" not in str(drift)

    def test_a_litellm_fallback_of_a_live_completion_on_replay_passes_through(self, tmp_path):
        import asyncio

        litellm = pytest.importorskip("litellm")
        from agentverify.cassette.io import save_cassette
        from agentverify.cassette.recorder import CassetteMode, LLMCassetteRecorder, OnMissingRequest

        request = NormalizedRequest(messages=[{"role": "user", "content": "hi"}], model="gpt-x")
        path = tmp_path / "lite.yaml"
        save_cassette(path, [(request, NormalizedResponse(content="replayed", stop_reason="stop"))], provider="litellm")
        passed = []
        with LLMCassetteRecorder(path, mode=CassetteMode.REPLAY, provider="litellm", on_missing=OnMissingRequest.FALLBACK):
            patched = litellm.acompletion
            cells = dict(zip(patched.__code__.co_freevars, patched.__closure__))
            scope, original = cells["scope"].cell_contents, cells["async_original"]

            async def fake(*args, **kwargs):
                passed.append(kwargs["model"])
                return "live"

            original.cell_contents = fake
            scope.litellm_sync_depth += 1  # a live completion() (a replay miss falling back) is running its fallbacks
            try:
                assert asyncio.run(litellm.acompletion(model="gpt-fallback", messages=[])) == "live"
            finally:
                scope.litellm_sync_depth -= 1
        assert passed == ["gpt-fallback"]
