"""Why the model stopped is recorded and replayed as it was, for every provider, streamed or not.

A response cut off at the token limit replays as cut off, so code that handles truncation can be tested on a cassette.
Older cassettes, recorded before the stop reason was kept, replay as before: inferred from whether there were tool calls.
"""

from __future__ import annotations

import pytest

from agentverify.cassette.adapters.base import NormalizedResponse, stop_reason_of
from agentverify.cassette.io import _deserialize_response, _serialize_response
from agentverify.models import TokenUsage


def test_the_cassette_keeps_the_stop_reason_and_older_ones_have_none():
    data = _serialize_response(NormalizedResponse(content="x", stop_reason="max_tokens"))
    assert data["stop_reason"] == "max_tokens" and _deserialize_response(data).stop_reason == "max_tokens"
    assert "stop_reason" not in _serialize_response(NormalizedResponse(content="x"))
    assert _deserialize_response({"content": "x"}).stop_reason is None
    assert _deserialize_response({"content": "x", "stop_reason": 3}).stop_reason is None


def test_stop_reason_of_gives_plain_text():
    import enum

    class Reason(str, enum.Enum):
        MAX = "MAX_TOKENS"

    value = stop_reason_of(Reason.MAX)
    assert value == "MAX_TOKENS" and type(value) is str
    assert stop_reason_of("") is None and stop_reason_of(None) is None and stop_reason_of(3) is None


class TestAnthropic:
    def _raw(self, stop_reason):
        from anthropic._models import construct_type
        from anthropic.types import Message

        return construct_type(type_=Message, value={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x", "stop_reason": stop_reason, "stop_sequence": None,
            "content": [{"type": "text", "text": "cut"}], "usage": {"input_tokens": 3, "output_tokens": 4},
        })

    def test_a_truncated_message_replays_truncated_as_the_sdk_type(self):
        from anthropic.types import Message, TextBlock

        from agentverify.cassette.adapters.anthropic import AnthropicAdapter

        adapter = AnthropicAdapter()
        normalized = adapter.normalize_response(self._raw("max_tokens"))
        assert normalized.stop_reason == "max_tokens"
        replayed = adapter.denormalize_response(normalized)
        assert isinstance(replayed, Message) and isinstance(replayed.content[0], TextBlock)
        assert replayed.stop_reason == "max_tokens" and replayed.role == "assistant"
        assert replayed.content[0].model_dump()["text"] == "cut" and replayed.usage.output_tokens == 4

    def test_an_older_cassette_infers_it(self):
        from agentverify.cassette.adapters.anthropic import AnthropicAdapter

        adapter = AnthropicAdapter()
        assert adapter.denormalize_response(NormalizedResponse(content="x")).stop_reason == "end_turn"
        tool = NormalizedResponse(tool_calls=[{"name": "t", "arguments": "not json"}])
        replayed = adapter.denormalize_response(tool)
        assert replayed.stop_reason == "tool_use" and replayed.content[0].input == {}
        assert adapter.denormalize_response(NormalizedResponse(content="x")).usage is None

    def test_a_stream_keeps_it(self):
        from anthropic._models import construct_type
        from anthropic.types import RawMessageStreamEvent

        from agentverify.cassette.adapters.anthropic import MessageEventAccumulator, message_events

        events = message_events(NormalizedResponse(content="cut", token_usage=TokenUsage(3, 4), stop_reason="max_tokens"))
        assert events[-2]["delta"]["stop_reason"] == "max_tokens"
        accumulator = MessageEventAccumulator()
        for event in events:
            accumulator.add(construct_type(type_=RawMessageStreamEvent, value=event))
        assert accumulator.result().stop_reason == "max_tokens"


class TestOpenAIChat:
    def _raw(self, finish_reason):
        from openai.types.chat import ChatCompletion

        return ChatCompletion.model_validate({
            "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-x",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "cut"}, "finish_reason": finish_reason}],
        })

    def test_a_truncated_completion_replays_truncated(self):
        from agentverify.cassette.adapters.openai import OpenAIAdapter

        adapter = OpenAIAdapter()
        normalized = adapter.normalize_response(self._raw("length"))
        assert normalized.stop_reason == "length"
        assert adapter.denormalize_response(normalized).choices[0].finish_reason == "length"
        assert adapter.denormalize_response(NormalizedResponse(content="x", stop_reason="not-a-reason")).choices[0].finish_reason == "stop"

    def test_a_stream_keeps_it(self):
        from openai._models import construct_type
        from openai.types.chat import ChatCompletionChunk

        from agentverify.cassette.adapters.openai import ChatChunkAccumulator, chat_chunks

        chunks = chat_chunks(NormalizedResponse(content="cut", stop_reason="length"), include_usage=False)
        assert chunks[-1]["choices"][0]["finish_reason"] == "length"
        accumulator = ChatChunkAccumulator()
        for chunk in chunks:
            accumulator.add(construct_type(type_=ChatCompletionChunk, value=chunk))
        assert accumulator.result().stop_reason == "length"


class TestOpenAIResponses:
    def test_an_incomplete_response_replays_incomplete(self):
        from openai.types.responses import Response

        from agentverify.cassette.adapters.openai_responses import denormalize_response, normalize_response, response_events

        raw = Response.model_validate({
            "id": "r1", "object": "response", "created_at": 0, "model": "gpt-x", "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"}, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "output": [{"type": "message", "id": "m", "role": "assistant", "status": "incomplete", "content": [{"type": "output_text", "text": "cut", "annotations": []}]}],
        })
        normalized = normalize_response(raw)
        assert normalized.stop_reason == "max_output_tokens"
        replayed = denormalize_response(normalized)
        assert replayed.status == "incomplete" and replayed.incomplete_details.reason == "max_output_tokens"
        assert response_events(normalized)[-1]["type"] == "response.incomplete"
        complete = NormalizedResponse(content="x")
        assert denormalize_response(complete).status == "completed" and response_events(complete)[-1]["type"] == "response.completed"
        assert normalize_response(denormalize_response(complete)).stop_reason is None


class TestBedrock:
    def test_a_truncated_converse_replays_truncated(self):
        from agentverify.cassette.adapters.bedrock import BedrockAdapter, ConverseStreamAccumulator

        adapter = BedrockAdapter()
        raw = {"output": {"message": {"role": "assistant", "content": [{"text": "cut"}]}}, "stopReason": "max_tokens", "usage": {"inputTokens": 3, "outputTokens": 4}}
        normalized = adapter.normalize_response(raw)
        assert normalized.stop_reason == "max_tokens" and adapter.denormalize_response(normalized)["stopReason"] == "max_tokens"
        assert adapter.denormalize_response(NormalizedResponse(content="x"))["stopReason"] == "end_turn"
        accumulator = ConverseStreamAccumulator()
        for event in adapter.replay_stream(normalized, {}, is_async=False)["stream"]:
            accumulator.add(event)
        assert accumulator.result().stop_reason == "max_tokens"


class TestGemini:
    def test_a_truncated_response_replays_truncated_as_the_sdk_type(self):
        from google.genai import types

        from agentverify.cassette.adapters.gemini import GeminiAdapter, GeminiChunkAccumulator

        adapter = GeminiAdapter()
        raw = types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text="cut")]), finish_reason=types.FinishReason.MAX_TOKENS)])
        normalized = adapter.normalize_response(raw)
        assert normalized.stop_reason == "MAX_TOKENS" and type(normalized.stop_reason) is str
        replayed = adapter.denormalize_response(normalized)
        assert isinstance(replayed, types.GenerateContentResponse) and replayed.candidates[0].finish_reason == types.FinishReason.MAX_TOKENS
        assert adapter.denormalize_response(NormalizedResponse(content="x")).candidates[0].finish_reason == types.FinishReason.STOP
        with pytest.warns(UserWarning):  # a reason from a newer SDK replays as recorded
            assert adapter.denormalize_response(NormalizedResponse(content="x", stop_reason="NEW_REASON")).candidates[0].finish_reason.value == "NEW_REASON"
        accumulator = GeminiChunkAccumulator()
        for chunk in adapter.replay_stream(normalized, {}, is_async=False):
            accumulator.add(chunk)
        assert accumulator.result().stop_reason == "MAX_TOKENS"
