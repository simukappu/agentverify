"""Cost per task: one version of the agent on the sample's five scenarios, measured on the live model.

A measurement, not a regression test: it runs only with ``--agentverify-live`` (Bedrock credentials needed), ten times per scenario, and writes each run's cost, tokens, and time. Run two versions or two models and compare:

    export LIBRARY_VERSION=simple-instructions
    LIBRARY_MODEL=us.anthropic.claude-haiku-5-5 pytest tests/test_measure_cost.py --agentverify-live --agentverify-results=haiku.jsonl
    LIBRARY_MODEL=us.openai.gpt-6-luna pytest tests/test_measure_cost.py --agentverify-live --agentverify-results=luna.jsonl
    agentverify compare haiku.jsonl luna.jsonl --by group

``LIBRARY_VERSION`` picks the agent version (default ``sop``) and ``LIBRARY_MODEL`` the model (default the one the cassettes were recorded with).

Prices come from LiteLLM's table, with ``prices.toml`` over it (``pyproject.toml`` points to it).
"""

import os
import sys
from pathlib import Path

import pytest

from agentverify import assert_that

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import library_agent  # noqa: E402
from test_renewal_requirements import SCENARIOS, check_requirements  # noqa: E402


@pytest.mark.agentverify(runs=10, group="renewal")
@pytest.mark.parametrize("name, request_text, status, renews", SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_cost_per_renewal(cassette, monkeypatch, request, name, request_text, status, renews):
    if not request.config.getoption("--agentverify-live"):
        pytest.skip("a measurement on the live model: run it with --agentverify-live")
    monkeypatch.setitem(library_agent.BOOK_STATUS, "default", status)
    version = os.environ.get("LIBRARY_VERSION", "sop")
    with cassette(f"{version}/{name}.yaml", provider="bedrock") as rec:
        library_agent.make_agent(version)(request_text)
    result = rec.to_execution_result()
    check_requirements(result)
    assert_that(renews or not any(c.name == "renew_book" for c in result.tool_calls), name="renews only when it should")
