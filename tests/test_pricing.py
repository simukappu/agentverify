"""Prices and what a run cost (agentverify.pricing)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agentverify import ExecutionResult, Step, TokenUsage
from agentverify import pricing
from agentverify.pricing import Price, Prices, call_cost, estimate_cost, load_prices, session_prices, unpriced, use_prices

pytest_plugins = ["pytester"]


@pytest.fixture
def fake_litellm(tmp_path, monkeypatch):
    table = {
        "sample_spec": {"input_cost_per_token": "n/a"},
        "us.anthropic.claude-sonnet-4-6": {"input_cost_per_token": 3.3e-06, "output_cost_per_token": 1.65e-05, "cache_read_input_token_cost": 3.3e-07, "cache_creation_input_token_cost": 4.125e-06},
        "gpt-4o-mini": {"input_cost_per_token": 1.5e-07, "output_cost_per_token": 6e-07},
        "broken": "not a dict",
    }
    (tmp_path / "model_prices_and_context_window_backup.json").write_text(json.dumps(table))
    monkeypatch.setattr(pricing.importlib.util, "find_spec", lambda name: SimpleNamespace(submodule_search_locations=[str(tmp_path)]) if name == "litellm" else None)
    monkeypatch.setattr(pricing.importlib.metadata, "version", lambda name: "1.83.0")
    yield
    use_prices(None)


def test_litellm_s_table_is_the_default(fake_litellm):
    prices = load_prices()
    assert prices.source == "litellm 1.83.0"
    sonnet = prices.price("us.anthropic.claude-sonnet-4-6")
    assert (sonnet.input, sonnet.output, sonnet.cache_read, sonnet.cache_write) == pytest.approx((3.3, 16.5, 0.33, 4.125))
    assert prices.price("bedrock/us.anthropic.claude-sonnet-4-6") is not None  # a provider prefix is dropped
    assert prices.price("gpt-4o-mini").cache_read is None
    assert prices.price("sample_spec") is None and prices.price(None) is None and prices.price("unknown/model") is None


def test_a_prices_file_overrides_model_by_model(fake_litellm, tmp_path):
    path = tmp_path / "prices.toml"
    path.write_text('[models."gpt-4o-mini"]\ninput = 0.10\noutput = 0.40\n\n[models."my-model"]\ninput = 1\noutput = 2\ncache_read = 0.5\n')
    prices = load_prices(path)
    assert prices.price("gpt-4o-mini") == Price(0.10, 0.40) and prices.price("my-model") == Price(1.0, 2.0, 0.5)
    assert prices.price("us.anthropic.claude-sonnet-4-6") is not None  # LiteLLM's stays for the rest
    assert prices.source == f"litellm 1.83.0 + {path}"
    assert load_prices("none") == Prices({}, None)


def test_without_litellm_only_the_file_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(pricing.importlib.util, "find_spec", lambda name: None)
    assert load_prices() == Prices({}, None)
    path = tmp_path / "p.toml"
    path.write_text('[models.m]\ninput = 1\noutput = 1\n')
    assert load_prices(path).source == str(path)
    monkeypatch.setattr(pricing.importlib.util, "find_spec", lambda name: SimpleNamespace(submodule_search_locations=[str(tmp_path / "empty")]))
    assert load_prices() == Prices({}, None)


def test_a_bad_prices_file_says_what_is_wrong(tmp_path, monkeypatch):
    monkeypatch.setattr(pricing.importlib.util, "find_spec", lambda name: None)
    for text in ("x = 1\n", '[models.m]\ninput = 1\n', '[models.m]\ninput = true\noutput = 1\n',
                 '[models.m]\ninput = -1\noutput = 1\n', '[models.m]\ninput = nan\noutput = 1\n', '[models.m]\ninput = 1\noutput = inf\n',
                 '[models.m]\ninput = 1\noutput = 1\ncache_read = true\n', '[models.m]\ninput = 1\noutput = 1\ncache_write = "0.3"\n'):
        path = tmp_path / "bad.toml"
        path.write_text(text)
        with pytest.raises(ValueError):
            load_prices(path)


def test_cost_splits_cache_reads_and_writes():
    price = Price(input=3.0, output=15.0, cache_read=0.3, cache_write=3.75)
    usage = TokenUsage(input_tokens=1_130_000, output_tokens=100_000, cache_read_tokens=1_000_000, cache_write_tokens=100_000)
    assert price.cost(usage) == pytest.approx(30_000 * 3e-6 + 100_000 * 15e-6 + 1_000_000 * 0.3e-6 + 100_000 * 3.75e-6)
    assert Price(3.0, 15.0).cost(usage) == pytest.approx(1_130_000 * 3e-6 + 100_000 * 15e-6)  # no cache price: charged as input


def test_estimate_cost_and_unpriced_models():
    prices = Prices({"a": Price(1.0, 2.0)}, "file")
    # A step with no model and no usage (a final answer built by hand) is not a call; it adds nothing.
    result = ExecutionResult(steps=[Step(index=0, model="a", token_usage=TokenUsage(1_000_000, 500_000)), Step(index=1, output="done")])
    assert estimate_cost(result, prices) == pytest.approx(2.0)
    # A step that names its model but has no usage is a call whose cost is unknown: the whole is unknown, not a partial sum.
    assert estimate_cost(ExecutionResult(steps=[*result.steps, Step(index=2, model="a")]), prices) is None
    assert estimate_cost(ExecutionResult(steps=[*result.steps, Step(index=2, source="probe", model="a")]), prices) is None
    assert estimate_cost(ExecutionResult(steps=[Step(index=0, model="b", token_usage=TokenUsage(1, 1))]), prices) is None
    assert estimate_cost(ExecutionResult(steps=[Step(index=0)]), prices) is None
    assert call_cost("a", None, prices) is None and call_cost("a", TokenUsage(1_000_000, 0), prices) == pytest.approx(1.0)
    assert unpriced(["a", "b", None, "b", "c"], prices) == ["b", "c"]


def test_session_prices_default_and_override(fake_litellm):
    use_prices(None)
    assert session_prices().source == "litellm 1.83.0"
    use_prices(Prices({"x": Price(1, 1)}, "test"))
    assert session_prices().source == "test" and unpriced(["x", "y"]) == ["y"]


def test_a_prices_file_in_the_settings_is_relative_to_them(pytester):
    import agentverify.plugin  # noqa: F401

    pytester.makefile(".toml", prices='[models.m]\ninput = 1\noutput = 2\n')
    pytester.makeini("[pytest]\nagentverify_prices = prices.toml\n")
    pytester.mkdir("sub")
    pytester.makepyfile(**{"sub/test_p": "from agentverify.pricing import session_prices\ndef test_p():\n    assert session_prices().price('m').output == 2\n"})
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(pytester.path / "sub")  # the file is found from the settings, not from where pytest runs
        pytester.runpytest_inprocess("-p", "agentverify", "-c", str(pytester.path / "tox.ini"), str(pytester.path / "sub")).assert_outcomes(passed=1)
    use_prices(None)


def test_an_absolute_prices_file_in_the_settings_is_used_as_it_is(pytester, tmp_path):
    import agentverify.plugin  # noqa: F401

    prices = tmp_path / "elsewhere.toml"
    prices.write_text('[models.m]\ninput = 1\noutput = 3\n')
    pytester.makeini(f"[pytest]\nagentverify_prices = {prices}\n")
    pytester.makepyfile("from agentverify.pricing import session_prices\ndef test_p():\n    assert session_prices().price('m').output == 3\n")
    pytester.runpytest_inprocess("-p", "agentverify").assert_outcomes(passed=1)
    use_prices(None)


def test_a_dated_model_takes_the_price_of_its_name():
    prices = Prices({"gpt-x": Price(1.0, 1.0), "claude-y": Price(2.0, 2.0)}, "test")
    assert prices.price("gpt-x-2026-11-03") == Price(1.0, 1.0) and prices.price("openai/gpt-x-20261103") == Price(1.0, 1.0)
    assert prices.price("claude-y@20261001") == Price(2.0, 2.0) and prices.price("gpt-x-mini") is None
