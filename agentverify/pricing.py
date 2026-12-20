"""Prices, and what a run cost: ``estimate_cost``.

agentverify ships no prices. By default they come from the table LiteLLM publishes with its package (``model_prices_and_context_window_backup.json``), read from disk without importing LiteLLM and without going to the network, so CI stays offline. A prices file of your own overrides it model by model, for discounts, regions, and contracts::

    # prices.toml: USD per 1M tokens
    [models."us.anthropic.claude-sonnet-4-6"]
    input = 3.30
    output = 16.50
    cache_read = 0.33
    cache_write = 4.125

Set it with the ``agentverify_prices`` setting or ``--agentverify-prices``; ``"none"`` turns pricing off. Provisional until 1.1.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Union

from agentverify.models import ExecutionResult, TokenUsage

_PER_MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens: input read at the full rate, output, and input read from and written to a prompt cache."""

    input: float
    output: float
    cache_read: Optional[float] = None
    cache_write: Optional[float] = None

    def cost(self, usage: TokenUsage) -> float:
        """What *usage* costs at this price, in USD. Cache tokens without a cache price are charged as input."""
        read = usage.cache_read_tokens if self.cache_read is not None else 0
        write = usage.cache_write_tokens if self.cache_write is not None else 0
        full = usage.input_tokens - read - write
        total = full * self.input + usage.output_tokens * self.output
        total += read * (self.cache_read or 0.0) + write * (self.cache_write or 0.0)
        return total / _PER_MILLION


@dataclass(frozen=True)
class Prices:
    """Prices by model id, and where they came from (``source``: ``"litellm 1.83.0"``, a file, both, or ``None`` for none)."""

    models: Mapping[str, Price] = field(default_factory=dict)
    source: Optional[str] = None

    def price(self, model: Optional[str]) -> Optional[Price]:
        """The price of *model*: its id as given, then without a provider prefix (``bedrock/us.anthropic...`` → ``us.anthropic...``)."""
        if not model:
            return None
        if model in self.models:
            return self.models[model]
        if "/" in model:
            return self.models.get(model.split("/", 1)[1])
        return None


def _litellm_table() -> tuple[dict[str, Price], Optional[str]]:
    """LiteLLM's published prices, read from the file in its package; empty when LiteLLM is not installed."""
    spec = importlib.util.find_spec("litellm")
    locations = list(spec.submodule_search_locations or []) if spec is not None else []
    path = next((Path(place) / "model_prices_and_context_window_backup.json" for place in locations if (Path(place) / "model_prices_and_context_window_backup.json").exists()), None)
    if path is None:
        return {}, None
    table: dict[str, Price] = {}
    for model, entry in json.loads(path.read_text(encoding="utf-8")).items():
        if not isinstance(entry, Mapping):
            continue
        prompt, completion = entry.get("input_cost_per_token"), entry.get("output_cost_per_token")
        if not isinstance(prompt, (int, float)) or not isinstance(completion, (int, float)):
            continue
        read, write = entry.get("cache_read_input_token_cost"), entry.get("cache_creation_input_token_cost")
        table[model] = Price(
            prompt * _PER_MILLION,
            completion * _PER_MILLION,
            read * _PER_MILLION if isinstance(read, (int, float)) else None,
            write * _PER_MILLION if isinstance(write, (int, float)) else None,
        )
    try:
        version = importlib.metadata.version("litellm")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover — a litellm package without metadata
        version = "unknown"
    return table, f"litellm {version}"


def _file_table(path: Union[str, Path]) -> dict[str, Price]:
    import tomllib

    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    models = data.get("models")
    if not isinstance(models, Mapping):
        raise ValueError(f"{path}: a prices file has a [models.\"<model id>\"] table per model, with input and output (USD per 1M tokens)")
    table: dict[str, Price] = {}
    for model, entry in models.items():
        if not isinstance(entry, Mapping) or not all(isinstance(entry.get(key), (int, float)) and not isinstance(entry.get(key), bool) for key in ("input", "output")):
            raise ValueError(f"{path}: {model!r} needs input and output prices (USD per 1M tokens)")
        extra = {key: entry[key] for key in ("cache_read", "cache_write") if isinstance(entry.get(key), (int, float))}
        table[str(model)] = Price(float(entry["input"]), float(entry["output"]), **{k: float(v) for k, v in extra.items()})
    return table


def load_prices(setting: Union[str, Path, None] = None) -> Prices:
    """The prices for a session: LiteLLM's table (when installed), with the prices file *setting* names over it; ``"none"`` for no prices."""
    if setting is not None and str(setting).strip().lower() == "none":
        return Prices({}, None)
    table, source = _litellm_table()
    if setting is not None and str(setting).strip():
        table = {**table, **_file_table(setting)}
        source = f"{source} + {setting}" if source else str(setting)
    return Prices(table, source)


_session: Optional[Prices] = None
_set = False  # whether the prices in use were set on purpose (a prices setting, or use_prices)


def session_prices() -> Prices:
    """The prices in use: those the pytest plugin set for the session, else the default (LiteLLM's, when installed)."""
    global _session
    if _session is None:
        _session = load_prices()
    return _session


def use_prices(prices: Optional[Prices], chosen: bool = True) -> None:
    """Set the prices in use (the pytest plugin does, from ``agentverify_prices``); ``None`` goes back to the default.

    *chosen* says the prices were set on purpose (a prices setting): replays are priced only then, so their ``total_cost_usd`` does not change with what is installed. Live runs are always priced.
    """
    global _session, _set
    _session = prices
    _set = prices is not None and chosen


def prices_were_set() -> bool:
    """Whether the prices in use were set on purpose, not just found (LiteLLM's table)."""
    return _set


def call_cost(model: Optional[str], usage: Optional[TokenUsage], prices: Optional[Prices] = None) -> Optional[float]:
    """What one LLM call cost, in USD; ``None`` when its model has no price or it reported no usage."""
    if usage is None:
        return None
    price = (prices or session_prices()).price(model)
    return None if price is None else price.cost(usage)


def estimate_cost(result: ExecutionResult, prices: Optional[Prices] = None) -> Optional[float]:
    """What *result* cost, in USD, from each step's model and token usage (``Step.model``, ``Step.token_usage``).

    ``None`` when a step that used tokens has no model or no price for it, so a partial sum is never taken for the whole. A cassette's result already has ``total_cost_usd``, priced call by call.
    """
    total = 0.0
    priced = False
    for step in result.steps:
        if step.token_usage is None:
            continue
        cost = call_cost(step.model, step.token_usage, prices)
        if cost is None:
            return None
        total, priced = total + cost, True
    return total if priced else None


def unpriced(models: Iterable[Optional[str]], prices: Optional[Prices] = None) -> list[str]:
    """The models among *models* that have no price, in order, once each."""
    found = prices or session_prices()
    seen: list[str] = []
    for model in models:
        if model and found.price(model) is None and model not in seen:
            seen.append(model)
    return seen


__all__ = ["Price", "Prices", "load_prices", "estimate_cost", "call_cost", "session_prices", "use_prices", "unpriced"]
