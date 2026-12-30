"""Tests for building ExecutionResults from OpenTelemetry traces."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agentverify import Handoff, ToolCall, assert_no_tool_errors, assert_step_uses_result_from, assert_tool_calls
from agentverify.traces import from_otel


def _span(name, span_id, parent=None, trace="t1", start=0, end=1, error=False, attributes=None, events=()):
    """A span as ReadableSpan.to_json() writes it (times in seconds past 2026-10-22T00:00:00Z)."""
    stamp = lambda s: f"2026-10-22T00:00:{s:06.3f}+00:00"  # noqa: E731
    return {
        "name": name,
        "context": {"trace_id": trace, "span_id": span_id},
        "parent_id": parent,
        "start_time": stamp(start),
        "end_time": stamp(end),
        "status": {"status_code": "ERROR" if error else "UNSET"},
        "attributes": attributes or {},
        "events": [{"name": n, "attributes": a} for n, a in events],
    }


def _latest_trace():
    """The current GenAI conventions: messages as attributes (Pydantic AI) or event attributes (Strands opt-in)."""
    out1 = [{"role": "assistant", "parts": [{"type": "tool_call", "name": "get_weather", "id": "c1", "arguments": {"city": "Tokyo"}}]}]
    out2 = [{"role": "assistant", "parts": [{"type": "reasoning", "content": "..."}, {"type": "text", "content": "Sunny, 22C."}]}]
    inp2 = [{"role": "user", "parts": [{"type": "text", "content": "Weather?"}]}, {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c1", "response": "sunny 22C"}]}]
    return [
        _span("invoke_agent forecaster", "a", attributes={"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "forecaster"}, end=4),
        _span("chat m", "c1", "a", start=0.1, end=0.5, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": json.dumps(out1), "gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 4}),
        _span("execute_tool get_weather", "x1", "a", start=0.6, end=0.7, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "get_weather", "gen_ai.tool.call.id": "c1", "gen_ai.tool.call.result": "sunny 22C"}),
        _span(
            "chat m",
            "c2",
            "a",
            start=1,
            end=2,
            attributes={"gen_ai.operation.name": "chat", "gen_ai.usage.input_tokens": 20, "gen_ai.usage.output_tokens": 5},
            events=[("gen_ai.client.inference.operation.details", {"gen_ai.input.messages": json.dumps(inp2), "gen_ai.output.messages": json.dumps(out2)})],
        ),
    ]


class TestConventions:
    def test_current_conventions(self):
        [result] = from_otel(_latest_trace())
        assert_tool_calls(result, expected=[ToolCall("get_weather", {"city": "Tokyo"})])
        assert result.steps[0].tool_results == ["sunny 22C"] and result.steps[0].agent == "forecaster"
        assert result.tool_calls[0].result == "sunny 22C"  # the call carries its result, as in a cassette's run
        assert_step_uses_result_from(result, step=1, depends_on=0, via="tool_result")
        assert result.final_output == "Sunny, 22C." and result.token_usage.input_tokens == 30
        assert result.duration_ms == pytest.approx(4000)
        assert result.handoffs == []

    def test_the_model_and_cache_tokens_price_the_trace(self):
        """Each step names its model (the one that answered, else the one asked for), so estimate_cost can price a trace."""
        from agentverify import Price, Prices, TokenUsage, estimate_cost

        spans = _latest_trace()
        spans[1]["attributes"].update({"gen_ai.request.model": "m", "gen_ai.response.model": "m-2026", "gen_ai.usage.cache_read.input_tokens": 6})
        spans[3]["attributes"].update({"gen_ai.request.model": "m", "gen_ai.usage.cache_creation.input_tokens": 8})  # the earlier name of cache_write
        [result] = from_otel(spans)
        assert [s.model for s in result.steps] == ["m-2026", "m"]
        assert result.steps[0].token_usage == TokenUsage(10, 4, cache_read_tokens=6) and result.steps[1].token_usage == TokenUsage(20, 5, cache_write_tokens=8)
        assert result.token_usage == TokenUsage(30, 9, 6, 8)
        prices = Prices({"m": Price(1.0, 1.0, cache_read=0.0, cache_write=1.0), "m-2026": Price(1.0, 1.0, cache_read=0.0)}, "test")
        assert estimate_cost(result, prices) == pytest.approx((4 + 4 + 25) / 1e6)

    def test_a_cache_counted_apart_from_the_input_is_added_in(self):
        """Some producers count the cache apart (Anthropic's and Bedrock's own counts): a cache larger than the input, or a total that adds it on top."""
        from agentverify import TokenUsage

        def usage(**attributes):
            [result] = from_otel([_span("chat m", "c", attributes={"gen_ai.operation.name": "chat", "gen_ai.request.model": "m", **attributes})])
            return result.steps[0].token_usage

        assert usage(**{"gen_ai.usage.input_tokens": 50, "gen_ai.usage.output_tokens": 1, "gen_ai.usage.cache_read.input_tokens": 5000}) == TokenUsage(5050, 1, 5000, 0)
        older = {"gen_ai.usage.input_tokens": 200, "gen_ai.usage.output_tokens": 10, "gen_ai.usage.cache_read_input_tokens": 100, "gen_ai.usage.cache_write_input_tokens": 20, "gen_ai.usage.total_tokens": 330}
        assert usage(**older) == TokenUsage(320, 10, 100, 20)
        # Inside already: the total is input plus output.
        assert usage(**{**older, "gen_ai.usage.total_tokens": 210}) == TokenUsage(200, 10, 100, 20)
        # With no total, the conventions' reading: the cache is inside.
        assert usage(**{"gen_ai.usage.input_tokens": 5000, "gen_ai.usage.output_tokens": 1, "gen_ai.usage.cache_read.input_tokens": 1000}) == TokenUsage(5000, 1, 1000, 0)
        # An odd attribute reads as a number where it can, else 0, and never stops the trace.
        assert usage(**{"gen_ai.usage.input_tokens": "12.0", "gen_ai.usage.output_tokens": 2, "gen_ai.usage.cache_read_input_tokens": "many",
                        "gen_ai.usage.cache_write.input_tokens": True, "gen_ai.usage.total_tokens": float("nan")}) == TokenUsage(12, 2, 0, 0)

    def test_a_call_with_no_usage_leaves_the_total_unknown(self):
        spans = _latest_trace()
        del spans[3]["attributes"]["gen_ai.usage.input_tokens"], spans[3]["attributes"]["gen_ai.usage.output_tokens"]
        [result] = from_otel(spans)
        assert result.steps[0].token_usage is not None and result.steps[1].token_usage is None and result.token_usage is None

    def test_openinference_model_and_cache_tokens(self):
        spans = [_span("llm", "l", attributes={"openinference.span.kind": "LLM", "llm.model_name": "gpt-x", "llm.token_count.prompt": 12, "llm.token_count.completion": 3,
                                              "llm.token_count.prompt_details.cache_read": 5, "llm.token_count.prompt_details.cache_write": 2})]
        [result] = from_otel(spans)
        assert result.steps[0].model == "gpt-x" and (result.steps[0].token_usage.cache_read_tokens, result.steps[0].token_usage.cache_write_tokens) == (5, 2)

    def test_earlier_conventions_as_strands_emits_them(self):
        choice = [{"toolUse": {"toolUseId": "t1", "name": "add", "input": {"a": 2}}}, "not-a-block", {"text": "thinking"}]
        spans = [
            _span("invoke_agent calc", "a", attributes={"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "calc"}),
            _span("execute_event_loop_cycle", "l", "a"),
            _span(
                "chat",
                "c",
                "l",
                start=0.1,
                attributes={"gen_ai.operation.name": "chat", "gen_ai.usage.prompt_tokens": 5, "gen_ai.usage.completion_tokens": 2},
                events=[("gen_ai.user.message", {"content": json.dumps([{"text": "2+?"}])}), ("gen_ai.choice", {"message": json.dumps(choice)})],
            ),
            _span(
                "execute_tool add",
                "x",
                "l",
                start=0.2,
                error=True,
                attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "add", "gen_ai.tool.call.id": "t1", "gen_ai.tool.status": "error"},
                events=[("gen_ai.choice", {"message": json.dumps([{"text": "Error: bad"}])}), ("gen_ai.tool.message", {"content": "{}"})],
            ),
        ]
        [result] = from_otel(spans)
        step = result.steps[0]
        assert [(c.name, c.arguments) for c in step.tool_calls] == [("add", {"a": 2})]
        assert step.tool_results == [[{"text": "Error: bad"}]] and step.tool_results_meta == [{"is_error": True}]
        assert step.output == "thinking" and step.agent == "calc" and step.token_usage.output_tokens == 2
        assert step.input_context == {"messages": [{"content": [{"text": "2+?"}]}]}
        with pytest.raises(AssertionError):
            assert_no_tool_errors(result)

    def test_openinference(self):
        attributes = {
            "openinference.span.kind": "LLM",
            "llm.token_count.prompt": 11,
            "llm.token_count.completion": 4,
            "llm.input_messages.0.message.role": "user",
            "llm.input_messages.0.message.content": "2+3?",
            "llm.output_messages.0.message.role": "assistant",
            "llm.output_messages.0.message.content": "",
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "add",
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": '{"a": 2, "b": 3}',
            "llm.output_messages.0.message.tool_calls.0.tool_call.id": "c1",
            "llm.output_messages.1.message.role": "assistant",
            "llm.output_messages.1.message.content": "adding",
        }
        spans = [
            _span("Math", "a", attributes={"openinference.span.kind": "AGENT", "agent.name": "Math"}),
            _span("response", "c", "a", attributes=attributes),
            _span("add", "x", "a", start=0.5, attributes={"openinference.span.kind": "TOOL", "tool.name": "add", "output.value": "5"}),
            _span("handoff to Other", "h", "a", start=0.6, attributes={"openinference.span.kind": "TOOL"}),
        ]
        [result] = from_otel(spans)
        step = result.steps[0]
        assert [(c.name, c.arguments) for c in step.tool_calls] == [("add", {"a": 2, "b": 3})]
        assert step.tool_results == [5] and step.output == "adding" and step.agent == "Math"
        assert step.input_context == {"messages": [{"role": "user", "content": "2+3?"}]}

    def test_without_message_content_tool_spans_supply_the_calls(self):
        spans = [
            _span("chat", "c", attributes={"gen_ai.operation.name": "chat"}),
            _span("execute_tool lookup", "x", start=0.2, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.call.arguments": '{"k": 1}'}),
            _span("execute_tool raw", "y", start=0.3, attributes={"gen_ai.operation.name": "execute_tool", "input.value": "plain text", "error.type": "Boom"}),
            _span("execute_tool (merged)", "z", start=0.4, attributes={"gen_ai.operation.name": "execute_tool"}),
        ]
        [result] = from_otel(spans)
        step = result.steps[0]
        assert [(c.name, c.arguments) for c in step.tool_calls] == [("lookup", {"k": 1}), ("raw", {"input": "plain text"})]
        assert step.tool_results == [None, None] and step.tool_results_meta == [{}, {"is_error": True}]
        assert step.token_usage is None and step.input_context is None and result.token_usage is None

    def test_nested_inference_spans_count_once_and_tool_names_match_without_ids(self):
        out = [{"role": "model", "parts": [{"type": "tool_call", "name": "f", "arguments": "not json"}, {"type": "tool_call", "name": "g"}]}, "bad"]
        spans = [
            _span("call_llm", "c", attributes={"gen_ai.operation.name": "generate_content", "gen_ai.output.messages": json.dumps(out)}),
            _span("generate_content m", "n", "c", attributes={"gen_ai.operation.name": "generate_content"}),
            _span("execute_tool f", "x", start=0.1, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "f", "gcp.vertex.agent.tool_response": '{"ok": true}'}),
        ]
        [result] = from_otel(spans)
        assert len(result.steps) == 1
        assert [(c.name, c.arguments) for c in result.steps[0].tool_calls] == [("f", {"input": "not json"}), ("g", {})]
        assert result.steps[0].tool_results == [{"ok": True}, None]  # g has no tool span

    @pytest.mark.parametrize("first_result", [None, "snow"])
    def test_name_fallback_preserves_later_id_matches(self, first_result):
        calls = [
            {"type": "tool_call", "name": "forecast", "id": "a", "arguments": {"city": "Oslo"}},
            {"type": "tool_call", "name": "forecast", "id": "b", "arguments": {"city": "Kyoto"}},
        ]
        spans = [
            _span("chat", "c", attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": json.dumps([{"parts": calls}])}),
            _span("execute_tool forecast", "x", start=1, end=2, error=True, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.call.id": "b", "gen_ai.tool.call.result": "unavailable"}),
        ]
        if first_result is not None:
            spans.append(_span("execute_tool forecast", "y", start=2, end=3, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.call.result": first_result}))

        [result] = from_otel(spans)
        assert [(call.call_id, call.result) for call in result.tool_calls] == [("a", first_result), ("b", "unavailable")]
        assert result.steps[0].tool_results == [first_result, "unavailable"]
        assert result.steps[0].tool_results_meta == [{}, {"is_error": True}]

    def test_handoffs_from_agent_changes(self):
        def agent(name, span_id, start):
            return [
                _span(f"invoke_agent {name}", span_id, start=start, end=start + 1, attributes={"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": name}),
                _span("chat", span_id + "c", span_id, start=start + 0.1, attributes={"gen_ai.operation.name": "chat"}),
            ]

        [result] = from_otel(agent("triage", "a", 0) + agent("billing", "b", 2))
        assert result.handoffs == [Handoff("triage", "billing", 0)]


class TestFormats:
    def test_sdk_spans(self):
        def sdk(name, span_id, parent=None, error=False):
            return SimpleNamespace(
                name=name,
                context=SimpleNamespace(trace_id=1, span_id=span_id),
                parent=SimpleNamespace(span_id=parent) if parent else None,
                status=SimpleNamespace(status_code=SimpleNamespace(name="ERROR" if error else "OK")),
                start_time=span_id * 1_000_000,
                end_time=None,
                attributes={"gen_ai.operation.name": "chat"} if name == "chat" else {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "t"},
                events=[SimpleNamespace(name="e", attributes=None)],
            )

        [result] = from_otel([sdk("chat", 1), sdk("tool", 2, parent=1, error=True)])
        assert result.steps[0].tool_calls[0].name == "t" and result.steps[0].tool_results_meta == [{"is_error": True}]

    def test_otlp_json_documents_and_files(self, tmp_path):
        def value(v):
            if isinstance(v, bool):
                return {"boolValue": v}
            if isinstance(v, int):
                return {"intValue": str(v)}
            if isinstance(v, float):
                return {"doubleValue": v}
            if isinstance(v, list):
                return {"arrayValue": {"values": [value(x) for x in v]}}
            if isinstance(v, dict):
                return {"kvlistValue": {"values": [{"key": k, "value": value(x)} for k, x in v.items()]}}
            if v is None:
                return {}
            return {"stringValue": v}

        def otlp(name, span_id, trace, start, attributes, status=0, parent=""):
            return {
                "traceId": trace,
                "spanId": span_id,
                "parentSpanId": parent,
                "name": name,
                "startTimeUnixNano": str(start * 1_000_000_000),
                "endTimeUnixNano": str((start + 1) * 1_000_000_000),
                "status": {"code": status},
                "attributes": [{"key": k, "value": value(v)} for k, v in attributes.items()],
                "events": [{"name": "e", "attributes": [{"key": "x", "value": value(1.5)}]}],
            }

        out = json.dumps([{"parts": [{"type": "tool_call", "name": "f", "arguments": {"q": "x"}}]}])
        document = {
            "resourceSpans": [
                {
                    "scopeSpans": [
                        {
                            "spans": [
                                otlp("chat", "c", "late", 5, {"gen_ai.operation.name": "chat"}),
                                otlp("chat", "d", "early", 1, {"gen_ai.operation.name": "chat", "gen_ai.output.messages": out, "gen_ai.usage.input_tokens": 3, "flag": True, "tags": ["a"], "meta": {"k": None}}),
                                otlp("execute_tool f", "e", "early", 2, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "f"}, status="STATUS_CODE_ERROR", parent="d"),
                            ]
                        }
                    ]
                },
                {"instrumentationLibrarySpans": [{"spans": []}]},
            ]
        }
        early, late = from_otel(document)
        assert early.steps[0].tool_calls[0].arguments == {"q": "x"} and early.steps[0].tool_results_meta == [{"is_error": True}]
        assert early.token_usage.input_tokens == 3 and late.steps[0].tool_calls == []
        single = tmp_path / "trace.json"
        single.write_text(json.dumps(document))
        lines = tmp_path / "traces.jsonl"
        lines.write_text(json.dumps(document) + "\n\n" + json.dumps({"resourceSpans": []}) + "\n")
        assert len(from_otel(single)) == len(from_otel(str(lines))) == 2

    # A tool span and the next model call a few nanoseconds apart, as Microsoft Agent Framework writes them
    # with message capture off (#7): no call ID links the tool to a chat, so the start times decide.
    _BASE = 1_790_000_000_000_000_000  # Unix nanoseconds, where a float millisecond cannot tell 100 ns apart

    @classmethod
    def _ns_spans(cls, gap, form):
        times = {"agent": (0, 60_000_000), "chat1": (10_000_000, 20_000_000), "tool": (30_000_000, 30_000_000), "chat2": (30_000_000 + gap, 50_000_000)}
        attributes = {
            "agent": {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "demo"},
            "chat1": {"gen_ai.operation.name": "chat"},
            "tool": {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "double", "gen_ai.tool.call.id": "call_1"},
            "chat2": {"gen_ai.operation.name": "chat"},
        }
        ids = {"agent": 1, "chat1": 2, "tool": 3, "chat2": 4}
        spans = []
        for name, (start, end) in times.items():
            start, end, parent = cls._BASE + start, cls._BASE + end, None if name == "agent" else 1
            if form == "otlp":
                spans.append({"traceId": "1" * 32, "spanId": f"{ids[name]:016x}", "parentSpanId": f"{parent:016x}" if parent else "", "name": name,
                              "startTimeUnixNano": str(start), "endTimeUnixNano": str(end),
                              "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attributes[name].items()]})
            elif form == "sdk":
                spans.append(SimpleNamespace(name=name, context=SimpleNamespace(trace_id=1, span_id=ids[name]), parent=SimpleNamespace(span_id=parent) if parent else None,
                                             status=None, start_time=start, end_time=end, attributes=attributes[name], events=[]))
            else:
                iso = lambda ns: datetime.fromtimestamp(ns // 1_000_000_000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{ns % 1_000_000_000:09d}Z"  # noqa: E731
                spans.append({"name": name, "context": {"trace_id": "t", "span_id": str(ids[name])}, "parent_id": str(parent) if parent else None,
                              "start_time": iso(start), "end_time": iso(end), "attributes": attributes[name]})
        return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]} if form == "otlp" else spans

    @pytest.mark.parametrize("form", ["otlp", "sdk", "to_json"])
    @pytest.mark.parametrize("gap", [1, 100])
    def test_a_tool_stays_with_the_model_call_before_it_by_nanoseconds(self, form, gap):
        [result] = from_otel(self._ns_spans(gap, form))
        assert [[call.name for call in step.tool_calls] for step in result.steps] == [["double"], []]
        assert [step.duration_ms for step in result.steps] == [10.0, pytest.approx(20.0 - gap / 1e6)]
        assert result.duration_ms == 60.0

    def test_iso_times_keep_every_fraction_digit(self):
        from agentverify.traces import _iso_ns

        whole = _iso_ns("2026-12-29T10:00:00Z")
        assert _iso_ns("2026-12-29T10:00:00.000000001Z") - whole == 1
        assert _iso_ns("2026-12-29T10:00:00,6Z") - whole == 600_000_000  # ISO 8601 allows a comma too
        assert _iso_ns("2026-12-29T19:00:00.5+09:00") - whole == 500_000_000

    @pytest.mark.parametrize("form", ["otlp", "sdk", "to_json"])
    def test_a_tool_that_starts_with_the_next_model_call_goes_to_the_one_before(self, form):
        # Microsoft Agent Framework on Windows often gives both the same integer nanosecond (#7).
        [result] = from_otel(self._ns_spans(0, form))
        assert [[call.name for call in step.tool_calls] for step in result.steps] == [["double"], []]

    @staticmethod
    def _tied(chat1_end, chat2_end):
        """Both chats and the tool start in the same nanosecond; the agent span starts earlier."""
        t = 1_790_000_000_030_000_000
        def sdk(name, span_id, start, end, attributes, parent=1):
            return SimpleNamespace(name=name, context=SimpleNamespace(trace_id=1, span_id=span_id), parent=SimpleNamespace(span_id=parent) if parent else None,
                                   status=None, start_time=start, end_time=end, attributes=attributes, events=[])
        return [
            sdk("invoke_agent", 1, t - 50, t + 100, {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "demo"}, parent=None),
            sdk("chat", 2, t, t + chat1_end, {"gen_ai.operation.name": "chat"}),
            sdk("execute_tool", 3, t, t, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "double", "gen_ai.tool.call.id": "call_1"}),
            sdk("chat", 4, t, t + chat2_end, {"gen_ai.operation.name": "chat", "gen_ai.output.messages": json.dumps([{"parts": [{"type": "text", "content": "4"}]}])}),
        ]

    @pytest.mark.parametrize("reverse", [False, True])
    def test_calls_that_start_together_keep_the_order_they_ended_in(self, reverse, recwarn):
        spans = self._tied(0, 50)
        [result] = from_otel(spans[::-1] if reverse else spans)
        assert [[call.name for call in step.tool_calls] for step in result.steps] == [["double"], []]
        assert result.final_output == "4" and not [w for w in recwarn if "from_otel" in str(w.message)]

    @pytest.mark.parametrize("reverse", [False, True])
    def test_calls_that_times_cannot_tell_apart_warn(self, reverse):
        spans = self._tied(0, 0)
        with pytest.warns(UserWarning, match="call ID on both") as caught:
            [result] = from_otel(spans[::-1] if reverse else spans)
        # Times cannot order them, so the input's order does (SDK spans come in the order they finished).
        expected = [(["double"], "4"), ([], None)] if reverse else [(["double"], None), ([], "4")]
        assert [([call.name for call in step.tool_calls], step.output) for step in result.steps] == expected
        assert caught[0].filename == __file__  # the warning points at the caller

    def test_a_tool_stays_with_its_own_agent_when_it_ties_with_that_agents_call(self):
        # Agent B's call starts earlier; agent A's call and A's tool start in the same nanosecond.
        t = 1_790_000_000_030_000_000
        def sdk(name, span_id, start, end, attributes, parent):
            return SimpleNamespace(name=name, context=SimpleNamespace(trace_id=1, span_id=span_id), parent=SimpleNamespace(span_id=parent) if parent else None,
                                   status=None, start_time=start, end_time=end, attributes=attributes, events=[])
        spans = [
            sdk("invoke_agent a", 1, t - 100, t + 100, {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "a"}, None),
            sdk("invoke_agent b", 2, t - 100, t + 100, {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "b"}, None),
            sdk("chat", 3, t - 50, t + 50, {"gen_ai.operation.name": "chat"}, 2),
            sdk("chat", 4, t, t + 10, {"gen_ai.operation.name": "chat"}, 1),
            sdk("execute_tool", 5, t, t + 5, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "look"}, 1),
        ]
        [result] = from_otel(spans)
        assert [(step.agent, [call.name for call in step.tool_calls]) for step in result.steps] == [("b", []), ("a", ["look"])]

    def test_a_tool_nested_in_a_model_call_stays_with_it(self):
        # Google ADK puts execute_tool under call_llm; on a coarse clock both start in the same tick.
        spans = [
            _span("call_llm", "p1", start=0, end=1, attributes={"gen_ai.operation.name": "chat"}),
            _span("call_llm", "p2", start=2, end=3, attributes={"gen_ai.operation.name": "chat"}),
            _span("execute_tool add", "x", "p2", start=2, end=2.5, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "add"}),
        ]
        [result] = from_otel(spans)
        assert [[call.name for call in step.tool_calls] for step in result.steps] == [[], ["add"]]

    def test_a_call_that_starts_and_ends_in_the_tools_tick_is_ambiguous(self):
        # A coarse clock: chat 2 starts and ends in the tick the tool starts in. Chat 2 may have asked for the tool,
        # or be the next call that finished at once; times cannot tell, so the earlier call gets it, with a warning.
        spans = [
            _span("chat", "c1", start=0, end=1, attributes={"gen_ai.operation.name": "chat"}),
            _span("execute_tool a", "x", start=2, end=2, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "a"}),
            _span("chat", "c2", start=2, end=2, attributes={"gen_ai.operation.name": "chat"}),
        ]
        with pytest.warns(UserWarning, match="more than one model call"):
            [result] = from_otel(spans)
        assert [[call.name for call in step.tool_calls] for step in result.steps] == [["a"], []]

    def test_calls_that_start_in_the_same_tick_before_a_tool_are_ambiguous(self):
        spans = [
            _span("chat", "c1", start=0, end=1, attributes={"gen_ai.operation.name": "chat"}),
            _span("chat", "c2", start=0, end=5, attributes={"gen_ai.operation.name": "chat"}),
            _span("execute_tool a", "x", start=2, end=2.5, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "a"}),
        ]
        with pytest.warns(UserWarning, match="more than one model call"):
            [result] = from_otel(spans[::-1])
        assert [[call.name for call in step.tool_calls] for step in result.steps] == [["a"], []]

    def test_among_possible_calls_the_one_that_named_the_tool_gets_it(self):
        named = json.dumps([{"parts": [{"type": "tool_call", "name": "search", "arguments": {}}]}])
        spans = [
            _span("chat", "c1", start=0, end=1, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": json.dumps([{"parts": [{"type": "text", "content": "hi"}]}])}),
            _span("chat", "c2", start=0, end=5, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": named}),
            _span("execute_tool search", "x", start=2, end=2.5, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search", "gen_ai.tool.call.result": "found"}),
        ]
        with pytest.warns(UserWarning, match="more than one model call"):
            [result] = from_otel(spans)
        assert [[(call.name, call.result) for call in step.tool_calls] for step in result.steps] == [[], [("search", "found")]]

    @pytest.mark.parametrize("tied_end", [2, 5])
    def test_a_call_that_starts_with_the_tool_and_names_it_gets_it(self, tied_end):
        # A coarse clock: the call that asked for the tool starts in the tool's tick, ending there or still streaming.
        named = json.dumps([{"parts": [{"type": "tool_call", "name": "search", "arguments": {}}]}])
        spans = [
            _span("chat", "c0", start=0, end=1, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": json.dumps([{"parts": [{"type": "text", "content": "hi"}]}])}),
            _span("chat", "c1", start=2, end=tied_end, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": named}),
            _span("execute_tool search", "x", start=2, end=3, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search", "gen_ai.tool.call.result": "found"}),
        ]
        with pytest.warns(UserWarning, match="more than one model call"):
            [result] = from_otel(spans)
        assert [[(call.name, call.result) for call in step.tool_calls] for step in result.steps] == [[], [("search", "found")]]

    def test_with_no_earlier_call_the_tied_call_that_names_the_tool_gets_it(self):
        named = json.dumps([{"parts": [{"type": "tool_call", "name": "search", "arguments": {}}]}])
        spans = [
            _span("chat", "c1", start=2, end=2, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": json.dumps([{"parts": [{"type": "text", "content": "hi"}]}])}),
            _span("chat", "c2", start=2, end=5, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": named}),
            _span("execute_tool search", "x", start=2, end=3, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search"}),
        ]
        with pytest.warns(UserWarning, match="more than one model call"):
            [result] = from_otel(spans)
        assert [[call.name for call in step.tool_calls] for step in result.steps] == [[], ["search"]]

    def test_a_call_whose_named_tool_has_another_id_does_not_take_it(self, recwarn):
        # #7: the next call names the same tool with its own ID, so it is not the owner of this tool span.
        other = json.dumps([{"parts": [{"type": "tool_call", "name": "double", "id": "call_2", "arguments": {}}]}])
        spans = self._ns_spans(0, "to_json")
        spans[3]["attributes"] = {**spans[3]["attributes"], "gen_ai.output.messages": other}
        [result] = from_otel(spans)
        assert [[call.call_id for call in step.tool_calls] for step in result.steps] == [["call_1"], ["call_2"]]
        assert not [w for w in recwarn if "from_otel" in str(w.message)]

    def test_a_tool_span_without_an_id_goes_to_the_call_that_named_it_with_one(self):
        named = json.dumps([{"parts": [{"type": "tool_call", "name": "search", "id": "c9", "arguments": {}}]}])
        spans = [
            _span("chat", "c0", start=0, end=1, attributes={"gen_ai.operation.name": "chat"}),
            _span("chat", "c1", start=2, end=5, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": named}),
            _span("execute_tool search", "x", start=2, end=3, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search", "gen_ai.tool.call.result": "found"}),
        ]
        with pytest.warns(UserWarning, match="more than one model call"):
            [result] = from_otel(spans)
        assert [[(call.name, call.result, call.call_id) for call in step.tool_calls] for step in result.steps] == [[], [("search", "found", "c9")]]

    def test_a_request_another_tool_span_took_is_used_up(self):
        # A coarse clock, no IDs: c1 asks for search once and gets tool A; c2, in tool B's tick, asks for it again.
        asks = json.dumps([{"parts": [{"type": "tool_call", "name": "search", "arguments": {}}]}])
        spans = [
            _span("chat", "c1", start=0, end=1, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": asks}),
            _span("execute_tool search", "a", start=1.5, end=1.8, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search", "gen_ai.tool.call.result": "A"}),
            _span("chat", "c2", start=2, end=2, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": asks}),
            _span("execute_tool search", "b", start=2, end=2.5, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search", "gen_ai.tool.call.result": "B"}),
        ]
        with pytest.warns(UserWarning, match="more than one model call"):
            [result] = from_otel(spans)
        assert [[call.result for call in step.tool_calls] for step in result.steps] == [["A"], ["B"]]

    def test_a_tool_span_matched_by_id_does_not_use_up_a_request_without_one(self):
        both = json.dumps([{"parts": [{"type": "tool_call", "name": "search", "id": "a", "arguments": {}}, {"type": "tool_call", "name": "search", "arguments": {}}]}])
        asks = json.dumps([{"parts": [{"type": "tool_call", "name": "search", "arguments": {}}]}])
        spans = [
            _span("chat", "c1", start=0, end=1, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": both}),
            _span("execute_tool search", "x1", start=1.5, end=1.8, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search", "gen_ai.tool.call.id": "a", "gen_ai.tool.call.result": "A"}),
            _span("execute_tool search", "x2", start=2, end=2.5, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search", "gen_ai.tool.call.result": "B"}),
            _span("chat", "c2", start=2, end=4, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": asks}),
        ]
        [result] = from_otel(spans)
        assert [[call.result for call in step.tool_calls] for step in result.steps] == [["A", "B"], [None]]

    def test_an_otlp_end_time_of_zero_is_no_end_time(self):
        def otlp(span_id, start, end):
            return {"traceId": "t", "spanId": span_id, "name": "chat", "startTimeUnixNano": str(start), "endTimeUnixNano": end,
                    "attributes": [{"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}}]}
        [result] = from_otel({"resourceSpans": [{"scopeSpans": [{"spans": [otlp("a", 1_000_000, "0"), otlp("b", 2_000_000, "3000000")]}]}]})
        assert [step.duration_ms for step in result.steps] == [0.0, 1.0]

    @pytest.mark.parametrize("earlier_end", [1, 2.5])
    def test_a_tool_that_runs_while_its_call_streams_stays_with_it(self, earlier_end, recwarn):
        # The latest call that started before the tool owns it, whether an earlier call has ended or is still running.
        spans = [
            _span("chat", "c0", start=0, end=earlier_end, attributes={"gen_ai.operation.name": "chat"}),
            _span("chat", "c1", start=2, end=4, attributes={"gen_ai.operation.name": "chat"}),
            _span("execute_tool a", "x1", start=3, end=3.5, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "a"}),
            _span("chat", "c2", start=5, end=6, attributes={"gen_ai.operation.name": "chat"}),
        ]
        [result] = from_otel(spans)
        assert [[call.name for call in step.tool_calls] for step in result.steps] == [[], ["a"], []]
        assert not [w for w in recwarn if "from_otel" in str(w.message)]

    @pytest.mark.parametrize("reverse", [False, True])
    def test_earlier_calls_that_times_cannot_tell_apart_warn(self, reverse):
        spans = [
            _span("chat", "a", start=0, end=1, attributes={"gen_ai.operation.name": "chat"}),
            _span("chat", "b", start=0, end=1, attributes={"gen_ai.operation.name": "chat"}),
            _span("execute_tool t", "x", start=2, end=3, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "t"}),
        ]
        with pytest.warns(UserWarning, match="more than one model call"):
            from_otel(spans[::-1] if reverse else spans)

    def test_odd_inputs(self):
        assert from_otel([]) == []
        spans = [_span("chat", "c", attributes={"gen_ai.operation.name": "chat"}), _span("orphan", "o", parent="missing", trace="t1")]
        spans[0]["start_time"] = None
        [result] = from_otel(spans)
        assert len(result.steps) == 1
        loop = [_span("chat", "a", parent="b", attributes={"gen_ai.operation.name": "chat"}), _span("x", "b", parent="a")]
        assert len(from_otel(loop)[0].steps) == 1  # a parent cycle does not hang


class TestReviewFixes:
    def test_google_adk_default_attributes(self):
        response = {"content": {"parts": [{"text": "plan", "thought": True}, {"function_call": {"id": "c1", "name": "add", "args": {"a": 1}}}, "bad"]}}
        final = {"content": {"parts": [{"text": "1"}]}}
        spans = [
            _span("call_llm", "p1", attributes={"gcp.vertex.agent.llm_response": json.dumps(response)}),
            _span("generate_content m", "g1", "p1", attributes={"gen_ai.operation.name": "generate_content"}),
            _span("execute_tool add", "x", start=0.5, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "add", "gen_ai.tool.call.id": "c1", "gcp.vertex.agent.tool_response": '{"status": "error", "error_message": "no"}'}),
            _span("call_llm", "p2", start=1, attributes={"gcp.vertex.agent.llm_response": json.dumps(final)}),
            _span("generate_content m", "g2", "p2", start=1, attributes={"gen_ai.operation.name": "generate_content"}),
            _span("call_llm", "p3", start=2, attributes={"gcp.vertex.agent.llm_response": json.dumps({"content": "not a dict"})}),
            _span("generate_content m", "g3", "p3", start=2, attributes={"gen_ai.operation.name": "generate_content"}),
        ]
        [result] = from_otel(spans)
        assert [(c.name, c.arguments) for c in result.steps[0].tool_calls] == [("add", {"a": 1})]
        assert result.steps[0].output is None and result.steps[0].tool_results_meta == [{"is_error": True}]
        assert result.final_output == "1" and result.steps[2].output is None

    def test_failed_tool_response_in_output_messages(self):
        response = json.dumps([{"parts": [{"type": "text", "content": "x"}]}, {"parts": [{"type": "tool_call_response", "response": "Error: kaboom"}]}])
        spans = [
            _span("chat", "c", attributes={"gen_ai.operation.name": "chat"}),
            _span("execute_tool boom", "x", start=0.1, error=True, attributes={"gen_ai.operation.name": "execute_tool"}, events=[("gen_ai.client.inference.operation.details", {"gen_ai.output.messages": response})]),
        ]
        assert from_otel(spans)[0].steps[0].tool_results == ["Error: kaboom"]

    def test_tools_attach_by_id_and_agent_and_keep_their_place(self):
        out = lambda *calls: json.dumps([{"parts": [{"type": "tool_call", "name": n, "id": i} for n, i in calls]}])  # noqa: E731
        spans = [
            _span("invoke_agent a", "A", start=0, end=5, attributes={"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "a"}),
            _span("invoke_agent b", "B", start=0, end=5, attributes={"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "b"}),
            _span("chat", "ca", "A", start=0.1, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": out(("weather", "w1"), ("handoff", None))}),
            _span("chat", "cb", "B", start=0.2, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": out(("stock", None))}),
            # b's model call came last, but the id ties weather to a; the agent ties stock to b.
            _span("execute_tool weather", "tw", "A", start=0.3, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "weather", "gen_ai.tool.call.id": "w1", "gen_ai.tool.call.result": "sunny"}),
            _span("execute_tool stock", "ts", "B", start=0.4, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "stock", "gen_ai.tool.call.result": "up"}),
        ]
        [result] = from_otel(spans)
        assert result.steps[0].tool_results == ["sunny", None] and result.steps[1].tool_results == ["up"]
        assert result.handoffs == []  # a and b ran in parallel

    def test_an_agent_called_as_a_tool_is_not_a_handoff(self):
        spans = [
            _span("invoke_agent boss", "A", start=0, end=5, attributes={"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "boss"}),
            _span("chat", "c1", "A", start=0.1, attributes={"gen_ai.operation.name": "chat"}),
            _span("execute_tool helper", "T", "A", start=1, end=2, attributes={"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "helper"}),
            _span("invoke_agent helper", "H", "T", start=1.1, end=1.9, attributes={"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "helper"}),
            _span("chat", "c2", "H", start=1.2, attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": json.dumps([{"parts": [{"type": "text", "content": "inner"}]}])}),
            _span("chat", "c3", "A", start=3, attributes={"gen_ai.operation.name": "chat"}),
        ]
        [result] = from_otel(spans)
        assert [s.agent for s in result.steps] == ["boss", "helper", "boss"]
        assert result.handoffs == [] and result.final_output is None

    def test_tools_before_any_model_call_and_without_one(self):
        tool = _span("execute_tool t", "x", start=0, attributes={"gen_ai.operation.name": "execute_tool"})
        [early] = from_otel([tool, _span("chat", "c", start=1, attributes={"gen_ai.operation.name": "chat"})])
        assert early.steps[0].tool_calls[0].name == "t"
        assert from_otel([tool])[0].steps == []

    def test_malformed_content_and_other_documents(self, tmp_path):
        spans = [
            _span("chat", "c", attributes={"gen_ai.operation.name": "chat", "gen_ai.output.messages": json.dumps([{"parts": None}, {"parts": ["x"]}])}, events=[("gen_ai.choice", {"message": json.dumps({"text": "object, not list"})})]),
        ]
        assert from_otel(spans)[0].final_output == "object, not list"
        lines = tmp_path / "mixed.jsonl"
        lines.write_text(json.dumps({"resourceLogs": []}) + "\n" + json.dumps({"resourceSpans": []}) + "\n")
        assert from_otel(lines) == []

    def test_unfinished_spans_have_no_negative_duration(self):
        span = _span("chat", "c", start=1, attributes={"gen_ai.operation.name": "chat"})
        span["end_time"] = None
        assert from_otel([span])[0].steps[0].duration_ms == 0

    def test_agents_named_on_the_model_calls_alone_still_hand_off(self):
        spans = [
            _span("chat", "c1", attributes={"gen_ai.operation.name": "chat", "gen_ai.agent.name": "a"}),
            _span("chat", "c2", start=1, attributes={"gen_ai.operation.name": "chat", "gen_ai.agent.name": "b"}),
        ]
        assert [(h.from_agent, h.to_agent) for h in from_otel(spans)[0].handoffs] == [("a", "b")]

    def test_timestamps_with_any_number_of_fractional_digits(self):
        span = _span("chat", "c", attributes={"gen_ai.operation.name": "chat"})
        span["start_time"], span["end_time"] = "2026-10-22T00:00:00.1Z", "2026-10-22T00:00:00.123456789Z"
        assert from_otel([span])[0].steps[0].duration_ms == pytest.approx(23.456789, abs=1e-3)
