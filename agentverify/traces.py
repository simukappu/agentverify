"""Build :class:`ExecutionResult` objects from OpenTelemetry traces of agent runs.

A production or staging trace becomes something the agentverify assertions can check: the tool calls and their arguments, the data passed between steps, tool errors, handoffs, and token usage, without a judge model::

    from agentverify import assert_no_tool_call
    from agentverify.traces import from_otel

    for result in from_otel("traces.jsonl"):
        assert_no_tool_call(result, forbidden_tools=["delete_user"])

Spans following the OpenTelemetry GenAI semantic conventions are read, in the current form (``gen_ai.input.messages`` / ``gen_ai.output.messages``, as span attributes or as attributes of the ``gen_ai.client.inference.operation.details`` event) and the earlier one (``gen_ai.choice`` and per-message events, as Strands Agents emits by default), as well as OpenInference spans (``llm.*`` / ``tool.*`` attributes). Message content is only in a trace when the instrumentation was told to capture it; without it, the steps still carry tool names, arguments from tool spans, errors, agents, and token usage.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from agentverify._step_builder import classify_tool_result_error
from agentverify.models import ExecutionResult, Step, TokenUsage, ToolCall, call_id_or_none, handoffs_from_agents
from agentverify import _json as safe_json

_INFERENCE_OPERATIONS = {"chat", "generate_content", "text_completion"}


@dataclass
class _Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    # Unix nanoseconds, kept as integers: a float millisecond at today's epoch cannot tell apart starts under ~0.24 µs apart.
    start: int
    end: int
    error: bool
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    @property
    def operation(self) -> str | None:
        return self.attributes.get("gen_ai.operation.name")

    @property
    def is_inference(self) -> bool:
        return self.operation in _INFERENCE_OPERATIONS or self.attributes.get("openinference.span.kind") == "LLM"

    @property
    def is_tool(self) -> bool:
        if "(merged)" in self.name or self.name.startswith("handoff to "):
            return False  # Google ADK's summary of parallel calls; OpenInference's handoff span
        return self.operation == "execute_tool" or self.attributes.get("openinference.span.kind") == "TOOL"

    @property
    def is_agent(self) -> bool:
        return self.operation == "invoke_agent" or self.attributes.get("openinference.span.kind") == "AGENT"


def from_otel(source: Any) -> list[ExecutionResult]:
    """One :class:`ExecutionResult` per trace in *source*, in the order the traces started.

    Args:
        source: A path to an OTLP JSON file (one document, or one per line as the collector's file exporter writes), an OTLP JSON document (``{"resourceSpans": [...]}``), a list of OpenTelemetry SDK spans (``ReadableSpan``, e.g. from ``InMemorySpanExporter.get_finished_spans()``), or a list of span dicts as ``ReadableSpan.to_json()`` writes them.
    """
    spans = list(_load(source))
    traces: dict[str, list[_Span]] = {}
    for span in spans:
        traces.setdefault(span.trace_id, []).append(span)
    ordered = sorted(traces.values(), key=lambda group: min(s.start for s in group))
    # Spans that start together keep the order they ended in, then the input's (the order SDK spans finished in).
    # A loop, not a comprehension: on Python 3.11 a comprehension is a frame of its own, which would move the warnings' stacklevel.
    results = []
    for group in ordered:
        results.append(_trace_to_result(sorted(group, key=lambda s: (s.start, s.end))))
    return results


# ---------------------------------------------------------------------------
# Loading the supported span formats into _Span
# ---------------------------------------------------------------------------


def _load(source: Any) -> Iterable[_Span]:
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding="utf-8")
        try:
            documents = [safe_json.loads(text)]
        except ValueError:
            documents = [safe_json.loads(line) for line in text.splitlines() if line.strip()]
        for document in documents:
            yield from _load(document)
        return
    if isinstance(source, dict):
        if "resourceSpans" in source:
            for resource in source["resourceSpans"]:
                for scope in resource.get("scopeSpans") or resource.get("instrumentationLibrarySpans") or []:
                    for span in scope.get("spans", []):
                        yield _from_otlp(span)
        elif "context" in source:
            yield _from_dict(source)
        # Other documents in the same file (resourceLogs, resourceMetrics) carry no spans.
        return
    for item in source:
        if isinstance(item, dict):
            yield from _load(item)
        else:
            yield _from_sdk(item)


def _otlp_value(value: dict[str, Any]) -> Any:
    for key in ("stringValue", "boolValue", "doubleValue"):
        if key in value:
            return value[key]
    if "intValue" in value:
        return int(value["intValue"])
    if "arrayValue" in value:
        return [_otlp_value(v) for v in value["arrayValue"].get("values", [])]
    if "kvlistValue" in value:
        return _otlp_attributes(value["kvlistValue"].get("values", []))
    return None


def _otlp_attributes(attributes: list[dict[str, Any]]) -> dict[str, Any]:
    return {a["key"]: _otlp_value(a.get("value", {})) for a in attributes or []}


def _from_otlp(span: dict[str, Any]) -> _Span:
    status = span.get("status") or {}
    return _Span(
        trace_id=span.get("traceId", ""),
        span_id=span.get("spanId", ""),
        parent_id=span.get("parentSpanId") or None,
        name=span.get("name", ""),
        start=int(span.get("startTimeUnixNano", 0)),
        end=int(span.get("endTimeUnixNano") or 0) or int(span.get("startTimeUnixNano", 0)),  # "0" is no end time
        error=status.get("code") in (2, "STATUS_CODE_ERROR"),
        attributes=_otlp_attributes(span.get("attributes", [])),
        events=[(e.get("name", ""), _otlp_attributes(e.get("attributes", []))) for e in span.get("events", [])],
    )


def _iso_ns(value: Any) -> int:
    """Unix nanoseconds from ISO 8601 text, with every fraction digit an exporter writes (up to 9)."""
    if isinstance(value, str):
        fraction = re.search(r"[.,](\d+)", value)
        # Whole seconds are exact as a float timestamp; the fraction is added as an integer.
        seconds = round(datetime.fromisoformat(re.sub(r"[.,]\d+", "", value.replace("Z", "+00:00"), count=1)).timestamp())
        return seconds * 1_000_000_000 + (int(fraction.group(1)[:9].ljust(9, "0")) if fraction else 0)
    return 0


def _from_dict(span: dict[str, Any]) -> _Span:
    """A span as ``ReadableSpan.to_json()`` writes it."""
    context = span.get("context") or {}
    status = span.get("status") or {}
    return _Span(
        trace_id=str(context.get("trace_id", "")),
        span_id=str(context.get("span_id", "")),
        parent_id=span.get("parent_id") or None,
        name=span.get("name", ""),
        start=_iso_ns(span.get("start_time")),
        end=_iso_ns(span.get("end_time") or span.get("start_time")),
        error=status.get("status_code") == "ERROR",
        attributes=dict(span.get("attributes") or {}),
        events=[(e.get("name", ""), dict(e.get("attributes") or {})) for e in span.get("events") or []],
    )


def _from_sdk(span: Any) -> _Span:
    parent = getattr(span, "parent", None)
    status = getattr(span, "status", None)
    code = getattr(getattr(status, "status_code", None), "name", None)
    return _Span(
        trace_id=format(span.context.trace_id, "032x"),
        span_id=format(span.context.span_id, "016x"),
        parent_id=format(parent.span_id, "016x") if parent is not None else None,
        name=span.name,
        start=int(span.start_time or 0),
        end=int(span.end_time or span.start_time or 0),
        error=code == "ERROR",
        attributes=dict(span.attributes or {}),
        events=[(e.name, dict(e.attributes or {})) for e in span.events or []],
    )


# ---------------------------------------------------------------------------
# One trace into an ExecutionResult
# ---------------------------------------------------------------------------


def _json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return safe_json.loads(value)
        except (ValueError, RecursionError):  # nesting too deep to parse: keep the text
            return value
    return value


def _attribute(span: _Span, key: str) -> Any:
    """An attribute of the span, or of one of its events (the current GenAI conventions allow both)."""
    if key in span.attributes:
        return span.attributes[key]
    for _, attributes in span.events:
        if key in attributes:
            return attributes[key]
    return None


def _ancestors(span: _Span, by_id: dict[str, _Span]) -> Iterable[_Span]:
    seen: set[str] = {span.span_id}
    current = by_id.get(span.parent_id) if span.parent_id else None
    while current is not None and current.span_id not in seen:
        seen.add(current.span_id)
        yield current
        current = by_id.get(current.parent_id) if current.parent_id else None


def _count(value: Any) -> int:
    """A token count from an attribute: a number, or text that reads as one; anything else is 0, so an odd attribute does not stop the trace."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value) if math.isfinite(value) else 0
    try:
        number = float(str(value))
    except ValueError:
        return 0
    return int(number) if math.isfinite(number) else 0


def _usage(span: _Span) -> TokenUsage | None:
    def first(*keys: str) -> Any:
        return next((span.attributes[k] for k in keys if span.attributes.get(k) is not None), None)

    # The input count holds the cached tokens too, in the GenAI conventions and in OpenInference; the cache attributes split them out.
    inputs = first("gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens", "llm.token_count.prompt")
    outputs = first("gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens", "llm.token_count.completion")
    if inputs is None and outputs is None:
        return None
    # cache_write is the current name, cache_creation the one it replaced; the underscore names are older still (Strands, OpenLLMetry).
    read = _count(first("gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.cache_read_input_tokens", "llm.token_count.prompt_details.cache_read"))
    write = _count(first("gen_ai.usage.cache_write.input_tokens", "gen_ai.usage.cache_creation.input_tokens", "gen_ai.usage.cache_write_input_tokens",
                         "gen_ai.usage.cache_creation_input_tokens", "llm.token_count.prompt_details.cache_write"))
    inputs, outputs = _count(inputs), _count(outputs)
    # The conventions put the cache inside the input count, but some producers count it apart (Anthropic's and Bedrock's own
    # counts): a cache larger than the input, or a total that adds it on top, says so, and it is added in. Without either,
    # the count is read as the conventions say: a producer that counts the cache apart and sends no total is undercounted.
    total = first("gen_ai.usage.total_tokens", "llm.token_count.total")
    apart = read + write > inputs or (total is not None and _count(total) != inputs + outputs and _count(total) == inputs + outputs + read + write)
    return TokenUsage(inputs + read + write if apart else inputs, outputs, read, write)


def _model(span: _Span) -> str | None:
    """The model the span's call used: the one that answered, else the one asked for (GenAI conventions), or OpenInference's name."""
    for key in ("gen_ai.response.model", "gen_ai.request.model", "llm.model_name"):
        value = span.attributes.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _arguments(value: Any) -> dict[str, Any]:
    value = _json(value)
    return value if isinstance(value, dict) else ({} if value in (None, "") else {"input": value})


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _output(span: _Span, parent: _Span | None = None) -> tuple[str | None, list[tuple[ToolCall, Any]]]:
    """The text and tool calls (with their ids) an inference span produced."""
    texts: list[str] = []
    calls: list[tuple[ToolCall, Any]] = []
    for message in _dicts(_json(_attribute(span, "gen_ai.output.messages"))):  # current GenAI conventions
        for part in _dicts(message.get("parts")):
            if part.get("type") == "text" and isinstance(part.get("content"), str):
                texts.append(part["content"])
            elif part.get("type") == "tool_call":
                calls.append((ToolCall(str(part.get("name", "")), _arguments(part.get("arguments"))), part.get("id")))
    for name, attributes in span.events:  # earlier GenAI conventions (Strands' default)
        if name == "gen_ai.choice":
            message = _json(attributes.get("message"))
            for block in _dicts(message if isinstance(message, list) else [message]):
                if isinstance(block.get("text"), str):
                    texts.append(block["text"])
                tool_use = block.get("toolUse")
                if isinstance(tool_use, dict):
                    calls.append((ToolCall(str(tool_use.get("name", "")), _arguments(tool_use.get("input"))), tool_use.get("toolUseId")))
    # Google ADK's default attributes, on its call_llm span around the model call.
    response = _json(span.attributes.get("gcp.vertex.agent.llm_response") or (parent.attributes.get("gcp.vertex.agent.llm_response") if parent else None))
    if not texts and not calls and isinstance(response, dict):
        for part in _dicts((response.get("content") or {}).get("parts") if isinstance(response.get("content"), dict) else None):
            if isinstance(part.get("text"), str) and not part.get("thought"):
                texts.append(part["text"])
            call = part.get("function_call")
            if isinstance(call, dict):
                calls.append((ToolCall(str(call.get("name", "")), _arguments(call.get("args"))), call.get("id")))
    index = 0
    while f"llm.output_messages.{index}.message.role" in span.attributes:  # OpenInference
        prefix = f"llm.output_messages.{index}.message"
        content = span.attributes.get(f"{prefix}.content")
        if isinstance(content, str) and content:
            texts.append(content)
        call_index = 0
        while f"{prefix}.tool_calls.{call_index}.tool_call.function.name" in span.attributes:
            base = f"{prefix}.tool_calls.{call_index}.tool_call"
            tool_call = ToolCall(span.attributes[f"{base}.function.name"], _arguments(span.attributes.get(f"{base}.function.arguments")))
            calls.append((tool_call, span.attributes.get(f"{base}.id")))
            call_index += 1
        index += 1
    calls = [(replace(call, call_id=call_id_or_none(call_id)), call_id) for call, call_id in calls]
    return ("".join(texts) if texts else None), calls


def _input_context(span: _Span) -> dict[str, Any] | None:
    messages = _json(_attribute(span, "gen_ai.input.messages"))
    if isinstance(messages, list):
        return {"messages": messages}
    index, collected = 0, []
    while f"llm.input_messages.{index}.message.role" in span.attributes:
        collected.append(
            {
                "role": span.attributes[f"llm.input_messages.{index}.message.role"],
                "content": span.attributes.get(f"llm.input_messages.{index}.message.content"),
            }
        )
        index += 1
    legacy = [_json(a.get("content")) for n, a in span.events if n in ("gen_ai.user.message", "gen_ai.tool.message")]
    collected += [{"content": c} for c in legacy if c is not None]
    return {"messages": collected} if collected else None


def _tool_result(span: _Span) -> Any:
    for key in ("gen_ai.tool.call.result", "output.value", "gcp.vertex.agent.tool_response"):
        value = _attribute(span, key)
        if value is not None:
            return _json(value)
    for message in _dicts(_json(_attribute(span, "gen_ai.output.messages"))):  # a failed call's response (Strands)
        for part in _dicts(message.get("parts")):
            if part.get("type") == "tool_call_response":
                return _json(part.get("response", part.get("result")))
    for name, attributes in span.events:  # earlier conventions: the result is the tool span's choice
        if name == "gen_ai.choice" and "message" in attributes:
            return _json(attributes["message"])
    return None


def _tool_meta(span: _Span) -> dict[str, Any]:
    if span.error or span.attributes.get("gen_ai.tool.status") == "error" or "error.type" in span.attributes:
        return {"is_error": True}
    # An error the tool returned rather than raised ({"status": "error", ...}), as the adapters read it.
    error = classify_tool_result_error(_tool_result(span))
    return {} if error is None else {"is_error": error}


def _agent(span: _Span, by_id: dict[str, _Span]) -> str | None:
    for candidate in (span, *_ancestors(span, by_id)):
        if candidate is span or candidate.is_agent:
            name = candidate.attributes.get("gen_ai.agent.name") or candidate.attributes.get("agent.name")
            if name:
                return str(name)
    return None


def _agent_span(span: _Span, by_id: dict[str, _Span]) -> _Span | None:
    return next((a for a in _ancestors(span, by_id) if a.is_agent), None)


def _trace_to_result(spans: list[_Span]) -> ExecutionResult:
    by_id = {s.span_id: s for s in spans}
    # A model call wrapped in another inference span (Google ADK's call_llm around generate_content) is one call.
    inference = [s for s in spans if s.is_inference and not any(a.is_inference for a in _ancestors(s, by_id))]
    tools = [s for s in spans if s.is_tool]
    tool_ids = {t.attributes.get("gen_ai.tool.call.id") for t in tools} - {None, ""}
    agent_spans = [_agent_span(s, by_id) for s in inference]
    outputs = [_output(s, by_id.get(s.parent_id or "")) for s in inference]

    # Each tool span belongs to one model call: the one whose tool call has its id, or else the
    # latest call before it in the same agent (parallel agents interleave in time).
    owner_by_id = {call_id: index for index, (_, calls) in enumerate(outputs) for _, call_id in calls if call_id}
    assigned: dict[int, list[_Span]] = {i: [] for i in range(len(inference))}
    for tool_span in tools:
        index = owner_by_id.get(tool_span.attributes.get("gen_ai.tool.call.id"))
        if index is None and inference:
            index = _owner_by_time(tool_span, inference, agent_spans, _agent_span(tool_span, by_id), by_id, outputs, tool_ids, assigned, owner_by_id)
        if index is not None:
            assigned[index].append(tool_span)

    steps: list[Step] = []
    for index, span in enumerate(inference):
        output, calls = outputs[index]
        tool_calls = [call for call, _ in calls]
        results: list[Any] = []
        meta: list[dict[str, Any]] = []
        unmatched = list(assigned[index])
        for (call, call_id) in calls:
            tool_span = next((t for t in unmatched if call_id and t.attributes.get("gen_ai.tool.call.id") == call_id), None)
            # A name match must not take a later call's exact ID match.
            tool_span = tool_span or next(
                (t for t in unmatched if _tool_name(t) == call.name and t.attributes.get("gen_ai.tool.call.id") not in owner_by_id),
                None,
            )
            if tool_span is None:
                # A call without a tool span (a handoff, a structured-output call) keeps its place.
                results.append(None)
                meta.append({})
                continue
            unmatched.remove(tool_span)
            results.append(_tool_result(tool_span))
            meta.append(_tool_meta(tool_span))
        # Without message content, tool spans are all there is to know about the calls.
        for tool_span in unmatched:
            arguments = _attribute(tool_span, "gen_ai.tool.call.arguments") or _attribute(tool_span, "gcp.vertex.agent.tool_call_args") or _attribute(tool_span, "input.value")
            tool_calls.append(ToolCall(_tool_name(tool_span), _arguments(arguments), call_id=call_id_or_none(_attribute(tool_span, "gen_ai.tool.call.id"))))
            results.append(_tool_result(tool_span))
            meta.append(_tool_meta(tool_span))
        # Each call carries its own result too (ToolCall.result), as in a cassette's run, not only the step's tool_results.
        tool_calls = [replace(call, result=result) if result is not None and call.result is None else call for call, result in zip(tool_calls, results)]
        steps.append(
            Step(
                index=index,
                source="llm",
                tool_calls=tool_calls,
                tool_results=results,
                tool_results_meta=meta or None,
                output=output,
                duration_ms=(span.end - span.start) / 1e6,
                token_usage=_usage(span),
                input_context=_input_context(span),
                model=_model(span),
                agent=_agent(span, by_id),
            )
        )

    nested = [agent is not None and any(a.is_tool for a in _ancestors(agent, by_id)) for agent in agent_spans]
    # Every step is a model call: the total is known only if each reported its usage, never a part for the whole.
    usages = [s.token_usage for s in steps if s.token_usage is not None]
    token_usage: TokenUsage | None = None
    if len(usages) == len(steps):
        for usage in usages:
            token_usage = usage if token_usage is None else token_usage + usage
    roots = [s for s in spans if s.parent_id is None or s.parent_id not in by_id]
    duration = (max(r.end for r in roots) - min(r.start for r in roots)) / 1e6 if roots else None
    # The answer is the outer agent's: an agent called as a tool answers its caller, not the user.
    final_output = next((s.output for s, inner in zip(reversed(steps), reversed(nested)) if s.output and not inner), None)
    result = ExecutionResult(
        steps=steps,
        token_usage=token_usage,
        duration_ms=duration,
        final_output=final_output,
        handoffs=_handoffs(steps, agent_spans, nested, by_id),
    )
    if token_usage is None and usages:
        result._reported_tokens = sum(u.total_tokens for u in usages)
    return result


def _owner_by_time(
    tool_span: _Span,
    inference: list[_Span],
    agent_spans: list[_Span | None],
    agent: _Span | None,
    by_id: dict[str, _Span],
    outputs: list[tuple[Any, list[tuple[ToolCall, Any]]]],
    tool_ids: set[Any],
    assigned: dict[int, list[_Span]],
    requested: dict[Any, int],
) -> int:
    """The model call a tool span with no matching call ID belongs to: the call it is nested in, or else by time.

    A call cannot ask for a tool in the instant it starts, so the owner is the latest call that started before the
    tool, and only if there is none, the first to end of the calls that started with it. The tool's own agent comes
    first (parallel agents interleave in time). Where the times leave more than one call possible, it warns.
    """
    ancestors = {a.span_id for a in _ancestors(tool_span, by_id)}
    nested = [i for i, s in enumerate(inference) if s.span_id in ancestors]
    if nested:
        return nested[-1]
    mine = [i for i, s in enumerate(inference) if agent_spans[i] is agent]
    for group in (mine, range(len(inference))):
        before = [i for i in group if inference[i].start < tool_span.start]
        tied = [i for i in group if inference[i].start == tool_span.start]
        if not before and not tied:
            continue
        # Either could have asked for the tool: calls before it that started in the same tick, calls with it that
        # also ended together, or a call that started and ended in the tool's own tick after an earlier one.
        if before:
            alike = [i for i in before if inference[i].start == inference[before[-1]].start]
        else:
            alike = [i for i in tied if inference[i].end == inference[tied[0]].end]
        # A call whose output names the tool asked for it, even one that started with the tool; otherwise the first to end.
        # The call's ID must not say otherwise: none, or, for a tool span without one, an ID no other tool span carries.
        own_id = tool_span.attributes.get("gen_ai.tool.call.id")
        fits = lambda call_id: not call_id or (not own_id and call_id not in tool_ids)  # noqa: E731
        # A request another tool span already took is used up.
        name = _tool_name(tool_span)
        by_time = lambda t: t.attributes.get("gen_ai.tool.call.id") not in requested  # noqa: E731
        names = lambda i: sum(call.name == name and fits(call_id) for call, call_id in outputs[i][1]) > sum(_tool_name(t) == name and by_time(t) for t in assigned[i])  # noqa: E731
        others = [i for i in tied if i not in alike]
        index = next((i for i in alike + others if names(i)), alike[0])
        if len(alike) > 1 or index != alike[0] or (before and any(inference[i].end <= tool_span.start for i in tied)):
            warnings.warn(
                f"from_otel: the tool span {tool_span.name!r} could belong to more than one model call by their times, "
                "so it was matched to the earliest that fits. A call ID on both the tool span and the model call matches it exactly.",
                stacklevel=4,
            )
        return index
    return 0


def _handoffs(steps: list[Step], agent_spans: list[_Span | None], nested: list[bool], by_id: dict[str, _Span]) -> list[Any]:
    """Agent changes between consecutive steps, except an agent called as a tool, and agents running in parallel."""
    handoffs = []
    for i, change in ((h.step, h) for h in handoffs_from_agents(steps)):
        j = next(k for k in range(i + 1, len(steps)) if steps[k].agent == change.to_agent)
        a, b = agent_spans[i], agent_spans[j]
        if nested[i] or nested[j]:
            continue
        if a is not None and b is not None and a is not b:
            related = a in _ancestors(b, by_id) or b in _ancestors(a, by_id)
            if not related and a.start < b.end and b.start < a.end:
                continue  # overlapping sibling agents: a ParallelAgent, not a handoff
        handoffs.append(change)
    return handoffs


def _tool_name(span: _Span) -> str:
    name = span.attributes.get("gen_ai.tool.name") or span.attributes.get("tool.name")
    if name:
        return str(name)
    return span.name.removeprefix("execute_tool ").strip()
