# Frameworks, Providers, and Mocking

How an agent's run becomes an `ExecutionResult`: from a dict, a framework adapter, or a converter of your own; which LLM providers cassettes record; and `MockLLM` for responses written in the test.

## Build an ExecutionResult

Every agentverify assertion takes an `ExecutionResult`. You can build one three ways:

1. **From a dict**: convenient for quick tests and fixtures, as in the [Quick Start](../README.md#quick-start).
2. **From a built-in adapter**: one-liner for LangChain, LangGraph, Strands Agents, OpenAI Agents SDK, Pydantic AI, Google ADK, and CrewAI. See [Framework Integration](#framework-integration).
3. **From a custom converter**: for frameworks or pure-Python agents not covered by a built-in adapter, map your output to the schema below. See [`examples/custom-converter-python-agent/`](../examples/custom-converter-python-agent) for a complete walkthrough with an Anthropic SDK agent, including a pre-recorded cassette and step-level tests.

The keys `from_dict()` takes (`steps`, or a flat `tool_calls` for one step, `token_usage`, `total_cost_usd`, `duration_ms`, `final_output`, `handoffs`) are in the [API reference](reference.md#result-objects); `from_json()`, `to_dict()`, and `to_json()` use the same shape.

## Framework Integration

### Built-in Adapters

One call turns a framework's result into an `ExecutionResult`:

| Framework | Adapter | Input |
|---|---|---|
| [LangChain](https://github.com/langchain-ai/langchain) | `from agentverify.frameworks.langchain import from_langchain` | Legacy `AgentExecutor.invoke()` dict |
| [LangGraph](https://github.com/langchain-ai/langgraph) | `from agentverify.frameworks.langgraph import from_langgraph` | `create_react_agent` / `create_supervisor` result dict, and LangChain 1.x `create_agent` result |
| [Strands Agents](https://github.com/strands-agents/sdk-python) | `from agentverify.frameworks.strands import from_strands` | The `Agent` after the call (its `messages` hold the conversation; the `AgentResult` does not). Token usage is that of the last `agent(...)` invocation, with the cache counted into the input. A tool result is the tool's answer (a lone JSON block's value, or the text), as a cassette holds it; the `toolResult` status is the error flag |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | `from agentverify.frameworks.openai_agents import from_openai_agents` | `RunResult` |
| [Pydantic AI](https://github.com/pydantic/pydantic-ai) | `from agentverify.frameworks.pydantic_ai import from_pydantic_ai` | `AgentRunResult` (pass `agent_name=` to name the steps' agent) |
| [Google ADK](https://github.com/google/adk-python) | `from agentverify.frameworks.google_adk import from_google_adk` | The events of `Runner.run()` / `run_async()`, streamed or not |
| [CrewAI](https://github.com/crewAIInc/crewAI) | `from agentverify.frameworks.crewai import from_crewai` | `CrewOutput` from `crew.kickoff()` (token usage is the crew total) |

LangChain 1.x `create_agent` returns a LangGraph graph, so pass its result to `from_langgraph`.

```python
from agentverify.frameworks.strands import from_strands

weather_agent("What's the weather in Seattle?")
execution_result = from_strands(weather_agent)  # the agent keeps its messages: clear them between tests
```

The legacy LangChain `AgentExecutor` keeps no token usage in its result: pass the history, `from_langchain(result, messages=memory.chat_memory.messages)`.

### Custom Converters

For other frameworks, build an `ExecutionResult` from your agent's output using a small converter function. See [`examples/custom-converter-python-agent/`](../examples/custom-converter-python-agent) for a complete reference: an Anthropic SDK ReAct agent paired with a ~80-line `converter.py`, a recorded cassette, and step-level tests.

## Supported LLM Providers

Install the extra for the SDK your agent uses:

| Provider | Extra |
|---|---|
| OpenAI | `pip install "agentverify[openai]"` |
| Amazon Bedrock | `pip install "agentverify[bedrock]"` |
| Google Gemini | `pip install "agentverify[gemini]"` |
| Anthropic | `pip install "agentverify[anthropic]"` |
| LiteLLM | `pip install "agentverify[litellm]"` |
| All providers | `pip install "agentverify[all]"` |

OpenAI models on Bedrock can be reached through boto3 or the OpenAI SDK; see [docs/cassettes.md](cassettes.md#recorded-and-unsupported-calls) for which provider records each route.

## LLM Mocking with MockLLM

`MockLLM` answers the agent's LLM calls with responses written in the test: for routing logic before anything is recorded, or for responses a real model rarely gives (errors, edge cases). Use cassettes for real model output and to catch prompt regressions.

```python
import pytest
from agentverify import (
    MockLLM, mock_response, ToolCall,
    assert_tool_calls, assert_no_tool_call,
)

def test_agent_routes_to_weather_tool():
    with MockLLM([
        mock_response(tool_calls=[("get_weather", {"city": "Tokyo"})]),
        mock_response(content="Tokyo is sunny, 22°C."),
    ], provider="openai") as rec:
        my_agent("What's the weather in Tokyo?")

    result = rec.to_execution_result()
    assert_tool_calls(result, expected=[ToolCall("get_weather", {"city": "Tokyo"})])
    assert_no_tool_call(result, forbidden_tools=["delete_user"])
```

Provide one `mock_response(content=..., tool_calls=[...])` per LLM call the agent makes ([arguments](reference.md#mockllm-and-mock_response)); one call too many raises `CassetteMissingRequestError`, so an under-specified test fails loudly.
