"""Tests for the Strands Agents framework adapter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentverify.frameworks.strands import from_strands
from agentverify.models import ExecutionResult, TokenUsage, ToolCall


def _make_strands_result(
    messages: list | None = None,
    metrics: dict | None = None,
    message: dict | None = None,
) -> SimpleNamespace:
    """Build a fake Strands AgentResult-like object."""
    state = SimpleNamespace(messages=messages or [])
    result = SimpleNamespace(state=state)
    if metrics is not None:
        result.metrics = metrics
    if message is not None:
        result.message = message
    return result


class TestFromStrands:
    """Tests for from_strands()."""

    def test_basic_tool_calls(self):
        """Extract tool calls from state.messages."""
        result = _make_strands_result(
            messages=[
                {
                    "content": [
                        {
                            "toolUse": {
                                "name": "list_directory",
                                "input": {"path": "/tmp"},
                            }
                        }
                    ]
                },
                {
                    "content": [
                        {
                            "toolUse": {
                                "name": "read_file",
                                "input": {"path": "/tmp/a.txt"},
                            }
                        }
                    ]
                },
            ]
        )

        er = from_strands(result)

        assert isinstance(er, ExecutionResult)
        assert len(er.tool_calls) == 2
        assert er.tool_calls[0] == ToolCall("list_directory", {"path": "/tmp"})
        assert er.tool_calls[1] == ToolCall("read_file", {"path": "/tmp/a.txt"})

    def test_token_usage(self):
        """Extract token usage from metrics."""
        result = _make_strands_result(
            metrics={"inputTokens": 100, "outputTokens": 50},
        )

        er = from_strands(result)

        assert er.token_usage is not None
        assert er.token_usage.input_tokens == 100
        assert er.token_usage.output_tokens == 50
        assert er.token_usage.total_tokens == 150

    def test_token_usage_counts_the_cache_into_input_tokens(self):
        """Strands counts cache reads and writes apart from inputTokens, as Bedrock does; input_tokens holds them all."""
        result = _make_strands_result(
            metrics={"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 100, "cacheWriteInputTokens": 20},
        )

        er = from_strands(result)

        assert er.token_usage == TokenUsage(130, 5, 100, 20)

    def test_token_usage_keeps_a_cache_already_in_input_tokens(self):
        """Some Strands providers fold the cache into inputTokens; as Strands decides, input + output == total says so."""
        result = _make_strands_result(
            metrics={"inputTokens": 130, "outputTokens": 5, "totalTokens": 135, "cacheReadInputTokens": 100, "cacheWriteInputTokens": 20},
        )
        assert from_strands(result).token_usage == TokenUsage(130, 5, 100, 20)
        apart = _make_strands_result(metrics={"inputTokens": 10, "outputTokens": 5, "totalTokens": 135, "cacheReadInputTokens": 100, "cacheWriteInputTokens": 20})
        assert from_strands(apart).token_usage == TokenUsage(130, 5, 100, 20)

    def test_token_usage_none_when_no_metrics(self):
        """token_usage is None when metrics attribute is absent."""
        result = _make_strands_result()
        # Remove metrics attribute entirely
        if hasattr(result, "metrics"):
            delattr(result, "metrics")

        er = from_strands(result)

        assert er.token_usage is None

    def test_token_usage_none_when_metrics_empty(self):
        """token_usage is None when metrics is falsy."""
        result = _make_strands_result(metrics={})

        er = from_strands(result)

        assert er.token_usage is None

    def test_final_output(self):
        """Extract final output from message.content text blocks."""
        result = _make_strands_result(
            message={
                "content": [
                    {"text": "Here is the analysis."},
                ]
            },
        )

        er = from_strands(result)

        assert er.final_output == "Here is the analysis."

    def test_final_output_uses_last_text_block(self):
        """When multiple text blocks exist, use the last one."""
        result = _make_strands_result(
            message={
                "content": [
                    {"text": "First block."},
                    {"text": "Second block."},
                ]
            },
        )

        er = from_strands(result)

        assert er.final_output == "Second block."

    def test_final_output_none_when_no_message(self):
        """final_output is None when message attribute is absent."""
        result = _make_strands_result()
        if hasattr(result, "message"):
            delattr(result, "message")

        er = from_strands(result)

        assert er.final_output is None

    def test_final_output_none_when_message_empty(self):
        """final_output is None when message is falsy."""
        result = _make_strands_result(message={})

        er = from_strands(result)

        assert er.final_output is None

    def test_tool_use_without_input(self):
        """toolUse without input key defaults to empty dict."""
        result = _make_strands_result(
            messages=[
                {
                    "content": [
                        {"toolUse": {"name": "get_status"}}
                    ]
                },
            ]
        )

        er = from_strands(result)

        assert len(er.tool_calls) == 1
        assert er.tool_calls[0] == ToolCall("get_status", {})

    def test_mixed_content_blocks(self):
        """Only toolUse blocks are extracted; text blocks are ignored."""
        result = _make_strands_result(
            messages=[
                {
                    "content": [
                        {"text": "Let me check."},
                        {"toolUse": {"name": "search", "input": {"q": "test"}}},
                        {"text": "Done."},
                    ]
                },
            ]
        )

        er = from_strands(result)

        assert len(er.tool_calls) == 1
        assert er.tool_calls[0].name == "search"

    def test_non_dict_message_skipped(self):
        """Non-dict messages in state.messages are skipped."""
        result = _make_strands_result(
            messages=["not a dict", 42, None],
        )

        er = from_strands(result)

        assert er.tool_calls == []

    def test_non_list_content_skipped(self):
        """Messages with non-list content are skipped."""
        result = _make_strands_result(
            messages=[
                {"content": "just a string"},
                {"content": 42},
            ],
        )

        er = from_strands(result)

        assert er.tool_calls == []

    def test_full_round_trip(self):
        """Full extraction with tool calls, metrics, and final output."""
        result = _make_strands_result(
            messages=[
                {
                    "content": [
                        {
                            "toolUse": {
                                "name": "list_directory",
                                "input": {"path": "/"},
                            }
                        }
                    ]
                },
                {
                    "content": [
                        {"toolResult": {"content": [{"text": "file1.txt"}]}}
                    ]
                },
                {
                    "content": [
                        {
                            "toolUse": {
                                "name": "read_file",
                                "input": {"path": "/file1.txt"},
                            }
                        }
                    ]
                },
            ],
            metrics={"inputTokens": 200, "outputTokens": 100},
            message={
                "content": [
                    {"text": "The directory contains one file."},
                ]
            },
        )

        er = from_strands(result)

        assert len(er.tool_calls) == 2
        assert er.tool_calls[0].name == "list_directory"
        assert er.tool_calls[1].name == "read_file"
        assert er.token_usage == TokenUsage(input_tokens=200, output_tokens=100)
        assert er.final_output == "The directory contains one file."

    def test_message_not_dict(self):
        """final_output is None when message is not a dict."""
        result = _make_strands_result()
        result.message = "not a dict"

        er = from_strands(result)

        assert er.final_output is None

    def test_final_output_none_when_content_empty_list(self):
        """final_output is None when message content is an empty list."""
        result = _make_strands_result(
            message={"content": []},
        )

        er = from_strands(result)

        assert er.final_output is None

    def test_final_output_none_when_no_text_blocks(self):
        """final_output is None when content has blocks but none with text."""
        result = _make_strands_result(
            message={
                "content": [
                    {"toolUse": {"name": "some_tool"}},
                    {"image": "data:..."},
                ]
            },
        )

        er = from_strands(result)

        assert er.final_output is None



class TestFromStrandsBranches:
    """Cover remaining strands branches."""

    def test_content_with_non_dict_block(self):
        """Content list with a non-dict entry is skipped without error."""
        result = _make_strands_result(
            messages=[
                {
                    "content": [
                        "not-a-dict",  # non-dict block — skipped
                        {
                            "toolUse": {
                                "name": "search",
                                "input": {"q": "x"},
                            }
                        },
                    ]
                },
            ]
        )
        er = from_strands(result)
        assert [tc.name for tc in er.tool_calls] == ["search"]

    def test_user_message_without_tool_results_and_no_prior_step(self):
        """A standalone user message sets pending_input_context but adds no step."""
        result = _make_strands_result(
            messages=[
                {"role": "user", "content": [{"text": "hello"}]},  # no toolResult, no prior assistant
                {
                    "role": "assistant",
                    "content": [{"text": "hi"}],
                },
            ]
        )
        er = from_strands(result)
        # One assistant step. pending_input_context carries the user message.
        assert len(er.steps) == 1
        assert er.steps[0].input_context == {"messages": [{"role": "user", "content": [{"text": "hello"}]}]}

    def test_user_tool_result_before_any_assistant_step_is_dropped(self):
        """Tool results before any assistant step are silently discarded (no prior step to attach to)."""
        result = _make_strands_result(
            messages=[
                {
                    "role": "user",
                    "content": [{"toolResult": {"r": 1}}],  # orphan tool result
                },
            ]
        )
        er = from_strands(result)
        assert er.steps == []

    def test_multiple_assistant_messages(self):
        """Multiple assistant messages each become a separate step."""
        result = _make_strands_result(
            messages=[
                {"role": "assistant", "content": [{"toolUse": {"name": "a", "input": {}}}]},
                {"role": "assistant", "content": [{"toolUse": {"name": "b", "input": {}}}]},
            ]
        )
        er = from_strands(result)
        assert len(er.steps) == 2


    def test_non_assistant_non_user_message_skipped(self):
        """A message with role='system' falls through both branches."""
        result = _make_strands_result(
            messages=[
                {"role": "system", "content": [{"text": "instructions"}]},
                {"role": "assistant", "content": [{"text": "ok"}]},
            ]
        )
        er = from_strands(result)
        # assistant + system-with-text produces one assistant step + system
        # is_assistant because has_text when role=system: role is "system"
        # and role is None is False → is_assistant = ("system" == "assistant") or (None and has_text) = False.
        # is_user = ("system" == "user") or (None and has_tool_result) = False.
        # So system message is fully skipped.
        assert len(er.steps) == 1

    def test_non_list_content_skipped(self):
        """Messages with content that is not a list are skipped."""
        result = _make_strands_result(
            messages=[
                {"role": "assistant", "content": "not-a-list"},  # skipped
                {"role": "assistant", "content": [{"text": "ok"}]},
            ]
        )
        er = from_strands(result)
        assert len(er.steps) == 1

    def test_no_state_no_token_usage_no_message(self):
        """AgentResult without state/metrics/message — still works."""
        result = SimpleNamespace()  # no state attribute at all
        er = from_strands(result)
        assert er.steps == []
        assert er.token_usage is None
        assert er.final_output is None

    def test_metrics_with_zero_tokens_produces_no_token_usage(self):
        """inputTokens=0 and outputTokens=0 leaves token_usage as None."""
        result = _make_strands_result(
            messages=[],
            metrics={"inputTokens": 0, "outputTokens": 0},
        )
        er = from_strands(result)
        assert er.token_usage is None


# ---------------------------------------------------------------------------
# tool invocation outcome (tool_results_meta)
# ---------------------------------------------------------------------------


class TestFromStrandsToolOutcome:
    def test_error_status_marks_error(self):
        result = _make_strands_result(
            messages=[
                {"role": "assistant", "content": [{"toolUse": {"name": "fetch", "input": {}}}]},
                {"role": "user", "content": [{"toolResult": {"status": "error", "content": [{"text": "503"}]}}]},
            ]
        )
        er = from_strands(result)
        assert er.steps[0].tool_result_is_error(0) is True

    def test_success_status_marks_non_error(self):
        result = _make_strands_result(
            messages=[
                {"role": "assistant", "content": [{"toolUse": {"name": "fetch", "input": {}}}]},
                {"role": "user", "content": [{"toolResult": {"status": "success", "content": [{"text": "ok"}]}}]},
            ]
        )
        er = from_strands(result)
        assert er.steps[0].tool_result_is_error(0) is False

    def test_no_status_is_unknown(self):
        result = _make_strands_result(
            messages=[
                {"role": "assistant", "content": [{"toolUse": {"name": "fetch", "input": {}}}]},
                {"role": "user", "content": [{"toolResult": {"content": [{"text": "ok"}]}}]},
            ]
        )
        er = from_strands(result)
        assert er.steps[0].tool_result_is_error(0) is None


class TestAgent:
    """The conversation lives on the Agent; the AgentResult a call returns does not carry it."""

    MESSAGES = [
        {"role": "user", "content": [{"text": "1+2?"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "add", "input": {"a": 1, "b": 2}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "status": "success", "content": [{"text": "3"}]}}]},
        {"role": "assistant", "content": [{"text": "It is 3."}]},
    ]

    def test_reads_the_agent(self):
        agent = SimpleNamespace(messages=self.MESSAGES, event_loop_metrics=SimpleNamespace(accumulated_usage={"inputTokens": 7, "outputTokens": 2}))
        result = from_strands(agent)
        assert [c.name for c in result.tool_calls] == ["add"]
        assert result.steps[0].tool_results_meta == [{"is_error": False}]
        assert result.final_output == "It is 3." and result.token_usage == TokenUsage(7, 2)

    def test_token_usage_is_the_last_calls(self):
        """accumulated_usage adds up every call on the agent; the steps are only the ones in agent.messages."""
        metrics = SimpleNamespace(latest_agent_invocation=SimpleNamespace(usage={"inputTokens": 5, "outputTokens": 1}), accumulated_usage={"inputTokens": 50, "outputTokens": 10})
        assert from_strands(SimpleNamespace(messages=self.MESSAGES, event_loop_metrics=metrics)).token_usage == TokenUsage(5, 1)

    def test_metrics_without_usage(self):
        agent = SimpleNamespace(messages=self.MESSAGES, event_loop_metrics=SimpleNamespace())
        assert from_strands(agent).token_usage is None

    def test_an_agent_that_has_not_answered(self):
        result = from_strands(SimpleNamespace(messages=self.MESSAGES[:1]))
        assert result.steps == [] and result.final_output is None
        # A message whose content is not a list of blocks is skipped.
        odd = SimpleNamespace(messages=[{"role": "assistant", "content": "plain"}])
        assert from_strands(odd).final_output is None

    def test_an_agent_result_says_to_pass_the_agent(self):
        agent_result = SimpleNamespace(state={}, message={"role": "assistant", "content": [{"text": "It is 3."}]}, metrics=SimpleNamespace())
        with pytest.raises(TypeError, match=r"from_strands\(agent\)"):
            from_strands(agent_result)


def test_tool_results_are_the_answers_not_the_envelopes():
    """A step's tool result is the tool's answer, as a cassette of the same run holds it; the envelope's status is the error flag."""
    from agentverify.frameworks.strands import from_strands

    messages = [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "a", "name": "presence", "input": {}}}, {"toolUse": {"toolUseId": "b", "name": "note", "input": {}}}, {"toolUse": {"toolUseId": "c", "name": "both", "input": {}}}]},
        {"role": "user", "content": [
            {"toolResult": {"toolUseId": "a", "status": "success", "content": [{"json": {"status": "known", "observed_at": "2026-12-11T10:00:00Z"}}]}},
            {"toolResult": {"toolUseId": "b", "status": "error", "content": [{"text": "a "}, {"text": "failure"}]}},
            {"toolResult": {"toolUseId": "c", "status": "success", "content": [{"json": {"k": 1}}, {"text": "and text"}]}},
        ]},
    ]
    from types import SimpleNamespace

    result = from_strands(SimpleNamespace(messages=messages))
    assert result.steps[0].tool_results == [{"status": "known", "observed_at": "2026-12-11T10:00:00Z"}, "a failure", [{"json": {"k": 1}}, {"text": "and text"}]]
    assert [m.get("is_error") for m in result.steps[0].tool_results_meta] == [False, True, False]
    from agentverify import Trace
    from agentverify.temporal import call

    assert call("presence", **{"result.status": "known"}).matches(Trace.from_result(result)[0])


def test_tool_results_follow_the_calls_not_the_finishing_order():
    """Concurrent tools finish in any order; the results are put in the order of the calls, by toolUseId."""
    from types import SimpleNamespace

    from agentverify.frameworks.strands import from_strands

    messages = [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "a", "name": "slow", "input": {}}}, {"toolUse": {"toolUseId": "b", "name": "fast", "input": {}}}]},
        {"role": "user", "content": [
            {"toolResult": {"toolUseId": "b", "status": "error", "content": [{"text": "fast failed"}]}},
            {"toolResult": {"toolUseId": "a", "status": "success", "content": [{"text": "slow ok"}]}},
        ]},
    ]
    step = from_strands(SimpleNamespace(messages=messages)).steps[0]
    assert step.tool_results == ["slow ok", "fast failed"]
    assert [m.get("is_error") for m in step.tool_results_meta] == [False, True]
    # Without ids (or with ids that name no call), the order stays as written.
    unnamed = [messages[0], {"role": "user", "content": [{"toolResult": {"status": "success", "content": [{"text": "x"}]}}, {"toolResult": {"toolUseId": "zz", "content": [{"text": "y"}]}}]}]
    assert from_strands(SimpleNamespace(messages=unnamed)).steps[0].tool_results == ["x", "y"]
    # An envelope with no content is an answer of None, not the envelope.
    empty = [messages[0], {"role": "user", "content": [{"toolResult": {"toolUseId": "a", "status": "success"}}]}]
    assert from_strands(SimpleNamespace(messages=empty)).steps[0].tool_results == [None, None]  # a: no content; b: no result


def test_a_call_without_a_result_keeps_its_place():
    from types import SimpleNamespace

    from agentverify.frameworks.strands import from_strands

    calls = {"role": "assistant", "content": [{"toolUse": {"toolUseId": i, "name": i, "input": {}}} for i in ("a", "b", "c")]}
    first = {"role": "user", "content": [{"toolResult": {"toolUseId": "c", "status": "success", "content": [{"text": "C"}]}}, {"toolResult": {"toolUseId": "a", "status": "error", "content": [{"text": "A"}]}}]}
    step = from_strands(SimpleNamespace(messages=[calls, first])).steps[0]
    assert step.tool_results == ["A", None, "C"] and [m.get("is_error") for m in step.tool_results_meta] == [True, None, False]
    later = {"role": "user", "content": [{"toolResult": {"toolUseId": "b", "status": "success", "content": [{"text": "B"}]}}]}
    assert from_strands(SimpleNamespace(messages=[calls, first, later])).steps[0].tool_results == ["A", "B", "C"]
