"""Cache tokens: read from every provider into TokenUsage, kept in cassettes, and replayed in each provider's own split."""

from __future__ import annotations

from types import SimpleNamespace

from agentverify import TokenUsage
from agentverify.cassette.adapters.anthropic import _anthropic_usage, _anthropic_usage_fields, message_events
from agentverify.cassette.adapters.base import NormalizedResponse
from agentverify.cassette.adapters.bedrock import _bedrock_usage
from agentverify.cassette.adapters.openai import _openai_usage
from agentverify.cassette.io import _deserialize_response, _serialize_response
from agentverify.models import token_count


def test_input_tokens_count_every_input_token():
    # Anthropic and Bedrock report the cache apart; agentverify's input_tokens holds it all.
    assert _anthropic_usage(SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=100, cache_creation_input_tokens=20)) == TokenUsage(130, 5, 100, 20)
    assert _anthropic_usage(SimpleNamespace(input_tokens=10, output_tokens=5)) == TokenUsage(10, 5)
    assert _bedrock_usage({"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 100, "cacheWriteInputTokens": 20}) == TokenUsage(130, 5, 100, 20)
    # Chat Completions (OpenAI, LiteLLM) already counts the cache in prompt_tokens.
    usage = SimpleNamespace(prompt_tokens=130, completion_tokens=5, prompt_tokens_details=SimpleNamespace(cached_tokens=100), cache_creation_input_tokens=20)
    assert _openai_usage(usage) == TokenUsage(130, 5, 100, 20)
    assert _openai_usage(SimpleNamespace(prompt_tokens=7, completion_tokens=1, prompt_tokens_details=None)) == TokenUsage(7, 1)
    assert token_count(True) == 0 and token_count(None) == 0 and token_count("3") == 0 and token_count(3) == 3


def test_cassettes_keep_cache_tokens_and_old_ones_read_as_before():
    response = NormalizedResponse(content="hi", token_usage=TokenUsage(130, 5, 100, 20))
    data = _serialize_response(response)
    assert data["token_usage"] == {"input_tokens": 130, "output_tokens": 5, "cache_read_tokens": 100, "cache_write_tokens": 20}
    assert _deserialize_response(data).token_usage == TokenUsage(130, 5, 100, 20)
    assert _serialize_response(NormalizedResponse(token_usage=TokenUsage(3, 4)))["token_usage"] == {"input_tokens": 3, "output_tokens": 4}
    assert _deserialize_response({"token_usage": {"input_tokens": 3, "output_tokens": 4}}).token_usage == TokenUsage(3, 4)


def test_replay_reports_anthropic_s_own_split():
    tokens = TokenUsage(130, 5, 100, 20)
    assert _anthropic_usage_fields(tokens) == {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20}
    assert _anthropic_usage_fields(None) == {"input_tokens": 0}
    start = message_events(NormalizedResponse(content="x", token_usage=tokens))[0]
    assert start["message"]["usage"] == {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20, "output_tokens": 0}


def test_totals_add_the_cache_too():
    assert TokenUsage(1, 2, 3, 4) + TokenUsage(10, 20, 30, 40) == TokenUsage(11, 22, 33, 44)
    assert TokenUsage(130, 5, 100, 20).total_tokens == 135
    assert TokenUsage.from_dict({"input_tokens": None}) == TokenUsage()
