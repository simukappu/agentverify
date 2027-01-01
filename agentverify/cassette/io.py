"""Cassette file I/O for recording and replaying LLM interactions.

Supports both YAML and JSON formats, auto-detected by file extension:
- ``.yaml`` / ``.yml`` → YAML (requires PyYAML)
- ``.json`` → JSON (stdlib only)

YAML is the default and recommended format for human readability and git diff friendliness.  JSON is useful when you want to avoid the PyYAML dependency or need machine-readable output.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
from agentverify.models import TokenUsage

from importlib.metadata import version as _pkg_version

#: Library version stamped into cassette metadata.
_AGENTVERIFY_VERSION = _pkg_version("agentverify")

_YAML_EXTENSIONS = {".yaml", ".yml"}
_JSON_EXTENSIONS = {".json"}


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _serialize_request(request: NormalizedRequest) -> dict[str, Any]:
    """Convert a *NormalizedRequest* to a plain dict."""
    data: dict[str, Any] = {
        "messages": request.messages,
        "model": request.model,
    }
    if request.tools is not None:
        data["tools"] = request.tools
    if request.parameters:
        data["parameters"] = request.parameters
    return data


def _serialize_response(response: NormalizedResponse) -> dict[str, Any]:
    """Convert a *NormalizedResponse* to a plain dict."""
    data: dict[str, Any] = {
        "content": response.content,
        "tool_calls": response.tool_calls,
    }
    if response.token_usage is not None:
        data["token_usage"] = response.token_usage.to_dict()
    else:
        data["token_usage"] = None
    if response.raw_metadata.get("model"):  # the model version the provider answered with
        data["model"] = response.raw_metadata["model"]
    if response.elapsed_ms is not None:
        data["elapsed_ms"] = response.elapsed_ms
    if response.stop_reason is not None:
        data["stop_reason"] = response.stop_reason
    return data


def _deserialize_request(data: dict[str, Any]) -> NormalizedRequest:
    """Reconstruct a *NormalizedRequest* from a loaded dict."""
    return NormalizedRequest(
        messages=data.get("messages", []),
        model=data.get("model", ""),
        tools=data.get("tools"),
        parameters=data.get("parameters", {}),
    )


def _deserialize_response(data: dict[str, Any]) -> NormalizedResponse:
    """Reconstruct a *NormalizedResponse* from a loaded dict."""
    token_usage: TokenUsage | None = None
    tu = data.get("token_usage")
    if tu is not None:
        token_usage = TokenUsage.from_dict(tu)
    return NormalizedResponse(
        content=data.get("content"),
        tool_calls=data.get("tool_calls"),
        token_usage=token_usage,
        raw_metadata={"model": data["model"]} if isinstance(data.get("model"), str) and data["model"] else {},
        elapsed_ms=float(data["elapsed_ms"]) if isinstance(data.get("elapsed_ms"), (int, float)) and not isinstance(data.get("elapsed_ms"), bool) else None,
        stop_reason=data["stop_reason"] if isinstance(data.get("stop_reason"), str) and data["stop_reason"] else None,
    )


def _parse_interactions(
    raw: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[NormalizedRequest, NormalizedResponse]]]:
    """Extract metadata and interactions from a parsed cassette document."""
    metadata: dict[str, Any] = raw.get("metadata", {})
    interactions: list[tuple[NormalizedRequest, NormalizedResponse]] = []
    for entry in raw.get("interactions", []):
        req = _deserialize_request(entry.get("request", {}))
        resp = _deserialize_response(entry.get("response", {}))
        interactions.append((req, resp))
    return metadata, interactions


def _build_document(
    interactions: list[tuple[NormalizedRequest, NormalizedResponse]],
    provider: str,
    model: str,
    tool_executions: list[dict[str, Any]] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the cassette document dict ready for serialization."""
    if not model and interactions:
        model = interactions[0][0].model

    metadata: dict[str, Any] = {
        "agentverify_version": _AGENTVERIFY_VERSION,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        **(extra_metadata or {}),
    }
    serialized: list[dict[str, Any]] = [
        {
            "request": _serialize_request(req),
            "response": _serialize_response(resp),
        }
        for req, resp in interactions
    ]
    document: dict[str, Any] = {"metadata": metadata, "interactions": serialized}
    if tool_executions is not None:
        document["tool_executions"] = tool_executions
    return document


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_cassette(
    path: Path | str,
) -> tuple[dict[str, Any], list[tuple[NormalizedRequest, NormalizedResponse]]]:
    """Load a cassette file (YAML or JSON, auto-detected by extension).

    Args:
        path: Path to the cassette file.

    Returns:
        A tuple of ``(metadata, interactions)``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    return _parse_interactions(load_document(path))


#: How much a YAML cassette may hold once its aliases are expanded: one unit per value, and one per 16 characters of a
#: scalar. A recording holds far less; a file of a few kilobytes that nests aliases (each a list of references to the
#: level below), or repeats an alias to a long string, holds billions.
MAX_EXPANDED_VALUES = 10_000_000


# Tags a cassette never needs, that build values the checks below would not see: merge keys expand while the
# document is constructed, and these make tuples. (Recordings do hold !!binary and !!set, for bytes such as an
# image block and for sets: they are counted like any other value.)
_REFUSED_TAGS = {f"tag:yaml.org,2002:{name}": name for name in ("merge", "pairs", "omap")}
# YAML 1.1 reads "1:2:3" as a base-60 number, which takes time quadratic in its length to build.
_NUMBER_TAGS = {"tag:yaml.org,2002:int", "tag:yaml.org,2002:float"}


def _load_yaml(stream: Any, path: Path) -> Any:
    """A YAML cassette, checked as a graph of nodes before any value is built: refused when it uses a tag in
    :data:`_REFUSED_TAGS`, refers to itself, nests deeper than agentverify can walk, or expands past
    :data:`MAX_EXPANDED_VALUES` units. Each node shared by aliases is measured once, so the check is linear."""
    import yaml
    from yaml.nodes import MappingNode, ScalarNode

    from agentverify._json import MAX_DEPTH

    loader = yaml.SafeLoader(stream)
    try:
        try:
            root = loader.get_single_node()
        except RecursionError:
            raise ValueError(f"{path}: the cassette nests too deep to read") from None
        if root is None:
            return {}
        measured: dict[int, tuple[int, int]] = {}  # node -> (units, height)
        open_: set[int] = set()
        stack: list[tuple[Any, bool]] = [(root, False)]
        while stack:
            node, done = stack.pop()
            if id(node) in measured and not done:
                continue
            if node.tag in _REFUSED_TAGS:
                raise ValueError(f"{path}: the cassette uses YAML {_REFUSED_TAGS[node.tag]} ({node.tag}), which agentverify does not read")
            if isinstance(node, ScalarNode):
                if node.tag in _NUMBER_TAGS and ":" in node.value and len(node.value) > 64:
                    raise ValueError(f"{path}: the cassette holds a base-60 number {len(node.value)} characters long")
                measured[id(node)] = (1 + len(node.value) // 16, 0)
                continue
            children = [n for pair in node.value for n in pair] if isinstance(node, MappingNode) else list(node.value)
            if not done:
                open_.add(id(node))
                stack.append((node, True))
                for child in children:
                    if id(child) in open_ and id(child) not in measured:
                        raise ValueError(f"{path}: the cassette refers to itself through a YAML alias")
                    stack.append((child, False))
                continue
            open_.discard(id(node))
            units = 1 + sum(measured[id(c)][0] for c in children)
            height = 1 + max((measured[id(c)][1] for c in children), default=0)
            if units > MAX_EXPANDED_VALUES:
                raise ValueError(f"{path}: the cassette's YAML aliases expand to more than {MAX_EXPANDED_VALUES:,} values")
            if height > MAX_DEPTH:
                raise ValueError(f"{path}: the cassette nests more than {MAX_DEPTH} deep")
            measured[id(node)] = (units, height)
        return loader.construct_document(root) or {}
    finally:
        loader.dispose()


def load_document(path: Path | str) -> dict[str, Any]:
    """Read a cassette file into its raw document: ``metadata``, ``interactions``, and ``tool_executions`` when recorded."""
    path = Path(path)
    suffix = path.suffix.lower()

    with path.open("r", encoding="utf-8") as fh:
        if suffix in _YAML_EXTENSIONS:
            import yaml

            raw = _load_yaml(fh, path)
        elif suffix in _JSON_EXTENSIONS:
            from agentverify._json import MAX_DEPTH, depth_exceeds

            try:
                raw = json.load(fh)
            except RecursionError:
                raise ValueError(f"{path}: the cassette nests too deep to read") from None
            if depth_exceeds(raw):
                raise ValueError(f"{path}: the cassette nests more than {MAX_DEPTH} deep")
        else:
            raise ValueError(
                f"Unsupported cassette file extension '{suffix}'. "
                f"Use .yaml, .yml, or .json."
            )

    return raw


def save_cassette(
    path: Path | str,
    interactions: list[tuple[NormalizedRequest, NormalizedResponse]],
    provider: str = "",
    model: str = "",
    tool_executions: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save interactions to a cassette file (YAML or JSON, auto-detected by extension).

    Args:
        path: Destination path. Extension determines format.
        interactions: List of ``(NormalizedRequest, NormalizedResponse)`` pairs.
        provider: Provider name for metadata (e.g. ``"openai"``).
        model: Model name for metadata (e.g. ``"gpt-4.1"``).
        tool_executions: Recorded tool calls, saved under ``tool_executions``. ``None`` leaves the key out (tools were not recorded).
        metadata: More keys for the ``metadata`` section (a live-run sample's run, test, tokens, and time).

    Raises:
        ValueError: If the file extension is not supported.
    """
    save_document(path, _build_document(interactions, provider, model, tool_executions, metadata))


def save_document(path: Path | str, document: dict[str, Any]) -> None:
    """Write a raw cassette document (YAML or JSON, by extension)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in _YAML_EXTENSIONS | _JSON_EXTENSIONS:
        raise ValueError(
            f"Unsupported cassette file extension '{suffix}'. "
            f"Use .yaml, .yml, or .json."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        if suffix in _YAML_EXTENSIONS:
            import yaml

            yaml.dump(
                document,
                fh,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )
        else:
            json.dump(document, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
