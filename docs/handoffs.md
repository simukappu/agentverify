# Handoffs in Detail

The details behind [Multi-Agent Handoffs](assertions.md#multi-agent-handoffs) in the README: where `result.handoffs` and `Step.agent` come from.

## From the Framework Adapters and Traces

`from_openai_agents`, `from_langgraph`, `from_google_adk`, `from_crewai`, and `from_otel` take agent names from the framework, and a handoff is a change of acting agent. Tool names are not read, so an ordinary tool named `transfer_to_savings` is not a handoff, and a handoff tool renamed with `tool_name_override` still is. In a trace, an agent called as a tool, or agents running in parallel, are not handoffs.

## From a Cassette

A cassette has no agent names. It reads handoffs from the tool calls that hand control over:

- `transfer_to_<agent>` / `transfer_back_to_<agent>`, as the OpenAI Agents SDK and langgraph-supervisor make them
- Google ADK's `transfer_to_agent(agent_name=...)`

Each step is named after the last handoff in its request history, or after the previous step's handoff when a new user turn follows that one. The first agent is unnamed (`Handoff(ANY, "research_expert")`), and returns to a supervisor are seen only when the framework writes them into the history, as langgraph-supervisor does by default.

## Comparing Names

Plain-string names compare as handoff tools spell them: `"Billing Agent"` matches `billing_agent`. `ANY` and `MATCHES` work as for tool arguments.
