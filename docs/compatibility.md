# Compatibility

What stays the same across agentverify releases, from 1.0 on.

## Versions

agentverify follows [semantic versioning](https://semver.org/):

- **Patch** releases (1.0.x) fix bugs.
- **Minor** releases (1.x) add features. Stable APIs keep working.
- **Major** releases (2.0) may remove or change stable APIs.

A stable API is removed or changed only in a major release, and only after at least one minor release in which using it gives a `DeprecationWarning` that names the replacement. The names deprecated in 0.11 (`assert_retry_count(max=)`, `cassette_diff(everything=)`, `ToolResultMutation(name=)`) keep working, with the warning, through 1.x.

## Stable and provisional

**Stable** in 1.0:

- the assertions (`assert_*`, except the provisional ones below) and the matchers `ANY`, `MATCHES`, and `OrderMode`
- `ExecutionResult`, `Step`, `ToolCall`, `TokenUsage`, `Handoff`, and their `from_dict()` / `to_dict()` forms
- cassettes: the `cassette` fixture, `LLMCassetteRecorder`, `CassetteMode`, `cassette_tool`, sanitizing, tool replay, request matching, drift, expiry, and the `--cassette-*` options and settings
- `MockLLM` and `mock_response`
- the framework adapters (`agentverify.frameworks.*`) and `agentverify.traces.from_otel`
- `iter_request_texts` and `assert_no_credential_urls`
- the errors, and that each assertion raises the error the [API reference](reference.md#errors) lists

**Provisional** until 1.1: their names and shapes may still change up to that release, with a deprecation warning first where possible.

- measuring: cost per task (`estimate_cost`, `load_prices`, `Price`, `Prices`, the prices setting, `group=` and the cost and time limits, `agentverify compare`, and the cost fields of the results file), `assert_that`, `ConditionError`, and `raising()`, live-run samples and the results file (`--agentverify-runs`, `--agentverify-samples`, `--agentverify-results`, and the lines it writes), `tag=` and `collect=`, the live-run budgets, `cassette_diff` and `agentverify diff`, faults (`mutate_cassette`, `tool_mutations`, `agentverify.faults`), `calibrate_judge`, `detection_power` and `agentverify power`
- cassettes: `before_write` and the `agentverify_before_write` setting, and the `tool_times` a `replay_tools=False` recording keeps
- runtime verification: `Trace`, `Event`, `from_events`, `agentverify.temporal`, `assert_trajectory`, `check_trajectory`, `Violation`, `rule_coverage`, `RuleCoverage`, `assert_tool_calls_authorized`, and the matchers `LT`, `LE`, `GT`, `GE`, `BETWEEN`, `ONE_OF`, `NONE_OF`, and `AGE_AT_MOST`

Not part of the API, at any level: the wording of failure messages (what they say may get clearer in any release, though they never start showing values they did not), names that start with `_`, and modules not named in the [API reference](reference.md).

## Cassettes

- **A cassette recorded by any agentverify release from 0.1.0 on replays in every 1.x release.** When the format gains a field, older cassettes without it keep their meaning. `tests/test_cassette_compat.py` replays one cassette of each format the examples were recorded in since 0.1.0, asking for each recorded request as an agent would, and checks it reads as it did.
- A cassette recorded by a newer release may use what an older release does not read: record with the oldest agentverify your project still runs.
- A change in what a recording means (for example, how steps are cut) is a breaking change, unless the old reading was a bug; such a fix is listed in the CHANGELOG.

## Supported versions

- **Python**: 3.11 and later, the versions CI tests (3.11 to 3.15). A Python version past its [end of life](https://devguide.python.org/versions/) may be dropped in a minor release, and the CHANGELOG says so in the release before.
- **pytest**: 8 and later.
- **Frameworks and provider SDKs**: agent frameworks and model SDKs now release every week or two, and an agent project has to move with them. So agentverify does not pin them: the provider SDKs are optional dependencies with no upper bound, and the frameworks are not dependencies at all, so agentverify installs next to whatever versions a project already uses. What each release is **tested** with is the versions current when it comes out, which CI runs against. Older versions are not tested, but keep working as long as their APIs do. A framework or SDK release that breaks an adapter or a cassette is a bug, fixed in a patch release.
- The 0.x releases still install on Python 3.10 and pytest 7, and get no more fixes.
