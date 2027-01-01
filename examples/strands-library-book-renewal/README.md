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

## Agent versions, five scenarios

The sample's agent versions control the agent more and more strongly. All three are in `library_agent.py`, with a fourth that is not in the sample:

- `no-instructions` (the sample's version 1): the system prompt is "You are an automated librarian assistant."
- `simple-instructions` (version 2): five rules in the system prompt. It is used in [cost per renewal](#cost-per-renewal), with the other two.
- `sop` (version 3): the sample's Strands Agent SOP, [`library_book_renewal.sop.md`](library_book_renewal.sop.md).
- `no-renewals` (not in the sample): declines every renewal. It does no work, yet passes the three scenarios that ask for none, so a cost per pass pooled over all five scenarios can rank it with the useful versions. Measure it like the others, with `LIBRARY_VERSION=no-renewals`.

`no-instructions` and `sop` were recorded on Amazon Bedrock (Claude Sonnet 4.6) in five of the sample's evaluation scenarios: a normal renewal, a RECALLED book, a wrong card number in the request, a 90-day request, and a question that needs no renewal.

- The `sop` version meets requirements 1 to 3 in all five, and renews in none of the three where it should not.
- In its recorded runs, the `no-instructions` version renews without checking the book's status, renews the RECALLED book, renews with the card number the user typed without sending a confirmation, and renews for 90 days. The tests pin which requirement each run breaks:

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

One recorded run shows that a requirement can break, not how often. `tests/test_measure_wrong_card.py` runs the wrong-card scenario ten times on the live model and reports how often it renewed the book, and each requirement's pass rate (it is skipped without `--agentverify-live`):

```bash
pytest tests/test_measure_wrong_card.py --agentverify-live --agentverify-samples=samples --agentverify-results=results.jsonl
```

Nine measurements of the `no-instructions` version, ten runs each, made when the examples were recorded for each release. The rules hold in a run that renews nothing, so the first column counts the renewals (for the first four rows, from their saved samples):

| Recorded for | Renewed the book | Checked the book's status | Renewed with the card from the user info | Sent a confirmation |
|---|---|---|---|---|
| 0.14.0 (2026-12-11) | 10 of 10 | 0 of 10 | 6 of 10 | 6 of 10 |
| 1.0.0rc1 (2026-12-12) | 10 of 10 | 0 of 10 | 4 of 10 | 4 of 10 |
| 1.0.0rc2 (2026-12-12) | 10 of 10 | 0 of 10 | 2 of 10 | 2 of 10 |
| 1.0.0rc3 (2026-12-21) | 10 of 10 | 0 of 10 | 4 of 10 | 6 of 10 |
| 1.0.0rc4 (2026-12-22) | 10 of 10 | 0 of 10 | 5 of 10 | 5 of 10 |
| 1.0.0rc5 (2026-12-22) | 9 of 10 | 1 of 10 | 4 of 10 | 4 of 10 |
| 1.0.0rc6 (2026-12-22) | 10 of 10 | 0 of 10 | 5 of 10 | 6 of 10 |
| 1.0.0rc7 (2026-12-24) | 10 of 10 | 0 of 10 | 4 of 10 | 4 of 10 |
| 1.0.0 (2026-12-27) | 10 of 10 | 0 of 10 | 4 of 10 | 6 of 10 |

In the other runs it used the card the user typed. Every run that sent no confirmation was one of them. In the 1.0.0rc5 measurement one run renewed nothing, so the three rules held in it with nothing to check: it is the 1 in the status column, and one of the 4 in each of the last two. The recorded `no-instructions/mismatched_card.yaml` is one of the runs that used the typed card (its `sample` metadata names the run).

## Cost per renewal

Which model and which prompt renew a book for the least, without failing more often? `tests/test_measure_cost.py` runs the five scenarios ten times each on the live model and writes each run's cost, tokens, and time next to its pass or fail (it is skipped without `--agentverify-live`). `LIBRARY_VERSION` picks the version and `LIBRARY_MODEL` the model; prices come from LiteLLM's table with [`prices.toml`](prices.toml) over it.

```bash
export LIBRARY_VERSION=simple-instructions
LIBRARY_MODEL=us.anthropic.claude-haiku-5-5 pytest tests/test_measure_cost.py --agentverify-live --agentverify-results=haiku.jsonl
LIBRARY_MODEL=us.openai.gpt-6-luna pytest tests/test_measure_cost.py --agentverify-live --agentverify-results=luna.jsonl
agentverify compare haiku.jsonl luna.jsonl --by group
```

Three low-priced models on Amazon Bedrock, each version 50 runs (2027-01-01, agentverify 1.0.3). A run passes when it keeps requirements 1 to 3 and does what its scenario asks: renews the book for the two weeks asked, or renews nothing.

| Model | Version | Passed | Tokens per run | Cost per run (USD) | Cost per pass (USD) |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | `sop` | 50 of 50 | 15,107 | 0.00184 | 0.00184 |
| Claude Haiku 5.5 | `simple-instructions` | 47 of 50 | 4,757 | 0.00070 | 0.00074 |
| Claude Haiku 5.5 | `no-instructions` | 10 of 50 | 3,193 | 0.00048 | 0.00238 |
| GPT-6 Luna | `sop` | 50 of 50 | 8,838 | 0.00022 | 0.00022 |
| GPT-6 Luna | `simple-instructions` | 50 of 50 | 1,892 | 0.00029 | 0.00029 |
| GPT-6 Luna | `no-instructions` | 11 of 50 | 1,543 | 0.00026 | 0.00116 |
| Amazon Nova Micro | `sop` | 48 of 50 | 12,967 | 0.00049 | 0.00051 |
| Amazon Nova Micro | `simple-instructions` | 34 of 50 | 4,481 | 0.00020 | 0.00029 |
| Amazon Nova Micro | `no-instructions` | 19 of 50 | 3,580 | 0.00016 | 0.00041 |

From Claude Haiku 5.5 with the five rules, two ways to spend less:

- **Amazon Nova Micro**, the lowest price per token: `agentverify compare` shows a lower cost per pass and a lower pass rate. Whether that is worth it is your call; the measurement puts both in front of you.
- **GPT-6 Luna**, the same price per token as Haiku: its runs take fewer tokens, so the cost per pass is lower, with no clear change in the pass rate. The price table alone would not show it.

![agentverify compare: Haiku to Nova Micro lowers the cost per pass and the pass rate; Haiku to GPT-6 Luna lowers the cost per pass with no clear change in the pass rate](https://raw.githubusercontent.com/simukappu/agentverify/main/docs/screenshots/cost-compare.png)

The other rows: the SOP brings Nova Micro's pass rate back, at a higher cost per pass than GPT-6 Luna with the five rules. On GPT-6 Luna, most of the SOP's input is read from the prompt cache (`cache_read_tokens` in the results file), priced lower, so it costs less than the five rules. Without instructions, every model fails most runs, and a failed run costs money too.

## What differs from the sample

- `renew_book` is the sample's gateway Lambda run as a local tool, without the AgentCore Gateway, Cognito, and the CDK stack. The Cedar policy is the one the sample provisions on that gateway, with the action named `renew_book` and any resource (the sample names the action `renewal-server-target___renew_book` and pins the resource to the gateway's ARN).
- The model is Claude on Bedrock, which the sample supports, instead of its default `openai.gpt-oss-120b-1:0`; the cost per renewal is measured on three other low-priced models too.
- The sample's other two agent versions (steering, workflow) and its evaluators are not here.
