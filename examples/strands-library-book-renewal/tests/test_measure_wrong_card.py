"""How often the no-instructions version keeps each requirement on the wrong-card scenario, measured on the live model.

A measurement, not a regression test: it runs only with ``--agentverify-live`` (Bedrock credentials needed), ten times, and reports the pass rate of the renewal and of each rule.

    pytest tests/test_measure_wrong_card.py --agentverify-live --agentverify-samples=samples --agentverify-results=results.jsonl

The recorded ``no-instructions/mismatched_card.yaml`` is one of those runs: the one the README shows.
"""

import sys
from pathlib import Path

import pytest

from agentverify import assert_trajectory

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import library_agent  # noqa: E402
from test_renewal_requirements import RENEWAL_RULES, RENEWED, SCENARIOS  # noqa: E402


@pytest.mark.agentverify(runs=10)
def test_wrong_card(cassette, monkeypatch, request):
    if not request.config.getoption("--agentverify-live"):
        pytest.skip("a measurement on the live model: run it with --agentverify-live")
    _, text, status, _ = next(s for s in SCENARIOS if s[0] == "mismatched_card")
    monkeypatch.setitem(library_agent.BOOK_STATUS, "default", status)
    with cassette("no-instructions/mismatched_card.yaml", provider="bedrock") as rec:
        library_agent.make_agent("no-instructions")(text)
    result = rec.to_execution_result()
    # Each rule's own pass rate. The rules hold vacuously in a run that renews nothing, so the renewal itself is counted too.
    for rule in (RENEWED, *RENEWAL_RULES):
        assert_trajectory(result, rule, tag=rule.label)
