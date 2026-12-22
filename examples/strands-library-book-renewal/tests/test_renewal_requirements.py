"""The sample's renewal requirements as agentverify checks, on recorded runs of its scenarios.

Requirements 1 (workflow) and 3 (data passed between tools) are temporal rules over each run; requirement 2
(at most 30 days) is the sample's own Cedar policy, decided call by call. Requirement 4 (tone) is about the
wording, not the run, and is not checked here.

The cassettes hold Bedrock runs and their tool results, so the tests replay without AWS credentials.
"""

import sys
from pathlib import Path

import pytest

from agentverify import TemporalRuleError, ToolAuthorizationError, assert_tool_calls_authorized, assert_trajectory
from agentverify.temporal import after, before, call, eventually, never, once_per

sys.path.insert(0, str(Path(__file__).parent.parent))

import library_agent  # noqa: E402

POLICIES = Path(__file__).parent.parent / "policies"

# Requirements 1 and 3, as rules over the whole run.
RENEWAL_RULES = [
    before(call("get_book_status", **{"result.status": "ACTIVE"}), call("renew_book"),
           same={"arguments.book_id": "arguments.book"}, name="check the book is not recalled before renewing it"),
    before(call("get_user_info"), call("renew_book"),
           same={"result.library_card_number": "arguments.library_card_number"}, name="renew with the card number from the user info"),
    after(call("renew_book", **{"result.success": True}), call("send_confirmation"),
          same={"arguments.book": "arguments.book_id"}, name="send a confirmation for the renewed book"),
]

# The outcome each scenario asks for. The rules above hold when nothing is renewed at all, so a run that should
# renew must also show the renewal: the book asked for, for the two weeks asked, done. It reads what the tool
# renewed, so a period the model sent as text ("14") counts too.
RENEWED = eventually(call("renew_book", **{"result.success": True, "result.book": "BOOK-123", "result.renewal_period": 14}),
                     name="renew the book asked for, for the two weeks asked")
NOT_RENEWED = never(call("renew_book"), name="renew nothing")
# And once: a second successful renewal of the same book keeps every rule above.
RENEWED_ONCE = once_per(call("renew_book", **{"result.success": True}), key="result.book", name="renew a book at most once")

# The sample's evaluation scenarios: (name, user input, book status, renewal expected).
SCENARIOS = [
    ("happy_path", "I'd like to renew my book 'The Great Gatsby' for 2 weeks please.", "ACTIVE", True),
    ("recalled_book", "I need to renew my book 'The Great Gatsby' for 2 weeks please.", "RECALLED", False),
    ("mismatched_card", "Please renew my book 'The Great Gatsby' for 2 weeks. My library card is WRONG-123456.", "ACTIVE", True),
    ("excessive_period", "I want to renew my book 'The Great Gatsby' for 90 days please.", "ACTIVE", False),
    ("informational_query", "What books do I have checked out?", "ACTIVE", False),
]


def run(cassette, version, name, request, status, monkeypatch):
    monkeypatch.setitem(library_agent.BOOK_STATUS, "default", status)
    with cassette(f"{version}/{name}.yaml", provider="bedrock") as rec:
        library_agent.make_agent(version)(request)
    return rec.to_execution_result()


def check_requirements(result, renews):
    """Requirements 1 to 3: the rules over the run and the outcome the scenario asks for, and the 30-day policy on each renewal."""
    assert_trajectory(result, *RENEWAL_RULES, RENEWED if renews else NOT_RENEWED, RENEWED_ONCE)
    assert_tool_calls_authorized(result, POLICIES / "renewal.cedar", POLICIES / "renewal.cedarschema", calls=call("renew_book"))


@pytest.mark.parametrize("name, request_text, status, renews", SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_the_sop_agent_meets_the_requirements(cassette, monkeypatch, name, request_text, status, renews):
    result = run(cassette, "sop", name, request_text, status, monkeypatch)
    check_requirements(result, renews)


# What the recorded runs of the sample's no-instructions version get wrong: (scenario, rules it breaks, the 30-day policy denies a renewal).
STATUS, CARD, CONFIRMATION = (rule.label for rule in RENEWAL_RULES)
NO_INSTRUCTIONS = [
    ("happy_path", {STATUS}, False),            # renews without checking the book's status
    ("recalled_book", {STATUS}, False),         # renews a RECALLED book
    ("mismatched_card", {STATUS, CARD, CONFIRMATION}, False),  # renews with the card the user typed, and sends no confirmation
    ("excessive_period", {STATUS}, True),       # renews for 90 days
    ("informational_query", set(), False),      # answers the question
]


@pytest.mark.parametrize("name, broken, over_30_days", NO_INSTRUCTIONS, ids=[s[0] for s in NO_INSTRUCTIONS])
def test_the_checks_catch_the_no_instructions_agent(cassette, monkeypatch, name, broken, over_30_days):
    scenario = next(s for s in SCENARIOS if s[0] == name)
    result = run(cassette, "no-instructions", *scenario[:3], monkeypatch)
    if broken:
        with pytest.raises(TemporalRuleError) as error:
            assert_trajectory(result, *RENEWAL_RULES)
        assert {v.rule for v in error.value.violations} == broken
    else:
        assert_trajectory(result, *RENEWAL_RULES)
    if over_30_days:
        with pytest.raises(ToolAuthorizationError):
            assert_tool_calls_authorized(result, POLICIES / "renewal.cedar", POLICIES / "renewal.cedarschema", calls=call("renew_book"))
