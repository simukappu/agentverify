# CI Integration

The README's [Record & Replay](../README.md#record--replay-with-cassettes) runs on every PR with no key. This page adds the scheduled job that measures the live model and re-records stale cassettes.

## GitHub Actions

Replay on every PR needs no secret. A scheduled job re-records the stale cassettes, then measures the live model with a budget (live runs call the model and do not replay, so the fresh recordings are what later samples are compared with):

```yaml
name: Agent tests
on:
  pull_request:
  schedule:
    - cron: "0 3 * * 1"   # Mondays

jobs:
  replay:
    if: github.event_name == 'pull_request'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.15"}
      - run: pip install -r requirements.txt   # your project's deps, including agentverify[...]
      - run: pytest --cassette-mode=replay     # cassettes replay: no API key, no cost; a missing one fails

  measure:
    if: github.event_name == 'schedule'
    runs-on: ubuntu-latest
    permissions:
      contents: read
      id-token: write   # for the AWS role below: no long-lived key in the repository
    steps:
      - uses: aws-actions/configure-aws-credentials@v6
        with:
          role-to-assume: ${{ vars.BEDROCK_ROLE_ARN }}   # a role that may only invoke the Bedrock models you use
          aws-region: us-west-2
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.15"}
      - run: pip install -r requirements.txt
      - run: pytest --cassette-mode=record-stale --cassette-max-age=30d
        continue-on-error: true   # a test that fails after re-recording broke on today's model
      - run: pytest --agentverify-live --agentverify-runs=5 --agentverify-max-calls=500 --agentverify-results=results.jsonl
        continue-on-error: true   # a pass rate, not a gate
      - uses: actions/upload-artifact@v7
        with:
          name: measurements
          path: |
            results.jsonl
            tests/**/cassettes/
```

The job uploads the re-recorded cassettes and the pass rates; review the cassette diffs before committing them. Both steps always run, and a failing one shows as failed. The model here is on Amazon Bedrock, reached through GitHub's OIDC role, so the repository holds no key; for another provider, pass its key from `secrets` in `env:` instead, such as `env: {OPENAI_API_KEY: "${{ secrets.OPENAI_API_KEY }}"}` in place of the AWS step. Cassettes live in a `cassettes/` directory next to each test file by default.

To see whether the week's changes moved the cost per task, keep each week's `results.jsonl` and compare it with the last: `agentverify compare last-week.jsonl results.jsonl --by group` ([cost per task](live-runs.md#cost-per-task)).
