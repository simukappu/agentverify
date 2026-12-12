# Strands Library Book Renewal Agent: runtime verification

The [Library Book Renewal Agent](https://github.com/strands-agents/samples/tree/main/python/05-technical-use-cases/steering/library-book-renewal-agent) from the Strands Agents samples, with its renewal requirements written as agentverify checks: temporal rules over each run, and the sample's own Cedar policy decided call by call.

## The requirements

The sample sets the librarian agent four requirements for a renewal. Three of them are about the run, so agentverify can check them exactly:

| Requirement (from the sample) | Check |
|---|---|
| 1. Follow the workflow: the book is not RECALLED and the user's card number is known before renewing; a confirmation after renewing | `before(call("get_book_status", **{"result.status": "ACTIVE"}), call("renew_book"), same={"arguments.book_id": "arguments.book"})`, and `after(call("renew_book", ...), call("send_confirmation"), ...)` |
| 2. A renewal of at most 30 days | the sample's AgentCore Policy, `context.input.renewal_period <= 30`, in [`policies/renewal.cedar`](policies/renewal.cedar), checked with `assert_tool_calls_authorized` |
| 3. Pass data between tools correctly: the card number from the user info; the renewed book's id on the confirmation | `same={"result.library_card_number": "arguments.library_card_number"}`, and `same={"arguments.book": "arguments.book_id"}` |
| 4. A positive, encouraging tone | not checked here: it is about the wording, for a judge (see [faults and judges](../../docs/faults.md#calibrating-a-judge)) |

[`tests/test_renewal_requirements.py`](tests/test_renewal_requirements.py) holds the rules.

## Two agent versions, five scenarios

The sample's agent versions control the agent more and more strongly. Two are here (`library_agent.py`):

- `no-instructions` (the sample's version 1): the system prompt is "You are an automated librarian assistant."
- `sop` (version 3): the sample's Strands Agent SOP, [`library_book_renewal.sop.md`](library_book_renewal.sop.md).

Each was recorded on Amazon Bedrock (Claude Sonnet 4.6) in five of the sample's evaluation scenarios: a normal renewal, a RECALLED book, a wrong card number in the request, a 90-day request, and a question that needs no renewal.

- The `sop` version meets requirements 1 to 3 in all five, and renews in none of the three where it should not.
- The `no-instructions` version renews without checking the book's status every time it renews, renews the RECALLED book, renews with the card number the user typed without sending a confirmation, and renews for 90 days. The tests pin which requirement each run breaks:

![The no-instructions version's runs checked: a renewal with the wrong card breaks three temporal rules, and a 90-day renewal is denied by the 30-day policy](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/runtime-verification.png)

## Run it

```bash
pip install -e "../..[dev]" -e ".[dev]"   # from this directory, in a clone of agentverify
pytest
```

The cassettes replay the recorded Bedrock calls and tool results, so no AWS credentials are needed. To record them again (Bedrock credentials with access to the model):

```bash
pytest --cassette-mode=record
```

A new recording is a new run of the model: the `no-instructions` version may then break different requirements than the tests expect.

## How often it happens

One recorded run shows that a requirement can break, not how often. `tests/test_measure_wrong_card.py` runs the wrong-card scenario ten times on the live model and reports each requirement's pass rate (it is skipped without `--agentverify-live`):

```bash
pytest tests/test_measure_wrong_card.py --agentverify-live --agentverify-samples=samples --agentverify-results=results.jsonl
```

Three measurements of the `no-instructions` version, ten runs each, made when the examples were recorded for each release:

| Recorded for | Checked the book's status | Renewed with the card from the user info | Sent a confirmation |
|---|---|---|---|
| 0.14.0 (2026-12-11) | 0 of 10 | 6 of 10 | 6 of 10 |
| 1.0.0rc1 (2026-12-12) | 0 of 10 | 4 of 10 | 4 of 10 |
| 1.0.0rc2 (2026-12-12) | 0 of 10 | 2 of 10 | 2 of 10 |

In the other runs it used the card the user typed, and sent no confirmation. The measurements range from 4 to 8 such runs in ten, which is why one recorded run says little about the rate. The recorded `no-instructions/mismatched_card.yaml` is one of the runs that used the typed card (its `sample` metadata names the run).

## What differs from the sample

- `renew_book` is the sample's gateway Lambda run as a local tool, without the AgentCore Gateway, Cognito, and the CDK stack. The Cedar policy is the one the sample provisions on that gateway, with the action named `renew_book` and any resource (the sample names the action `renewal-server-target___renew_book` and pins the resource to the gateway's ARN).
- The model is Claude on Bedrock, which the sample supports, instead of its default `openai.gpt-oss-120b-1:0`.
- The sample's other three agent versions (simple instructions, steering, workflow) and its evaluators are not here.
