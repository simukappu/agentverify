"""Old cassettes keep replaying: each format agentverify has written since 0.1.0 reads back as the same ExecutionResult.

``tests/compat/cassettes`` holds one cassette per format version (each version whose recorder wrote a cassette in the examples), as recorded then (an example's cassette at the release that wrote it). ``tests/compat/expected`` holds the ``ExecutionResult`` each one reads as. A change that reads one differently fails here: either keep reading the old form, or, when a reading was wrong, update the expected file in the same change and say why in the CHANGELOG.

Regenerate an expected file only on purpose: ``AGENTVERIFY_WRITE_COMPAT=1 pytest tests/test_cassette_compat.py``.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
import yaml

from agentverify import CassetteMode, LLMCassetteRecorder, Trace

HERE = Path(__file__).parent / "compat"
CASSETTES = sorted((HERE / "cassettes").glob("*.yaml"))


@pytest.fixture(autouse=True)
def _no_prices():
    """Readings must not depend on which price table is installed."""
    from agentverify.pricing import Prices, use_prices

    use_prices(Prices())
    yield
    use_prices(None)


def _reading(path: Path) -> dict:
    """Replay the cassette as an agent would, asking for each recorded request in turn, without patching an SDK (so no provider package is needed)."""
    provider = yaml.safe_load(path.read_text(encoding="utf-8"))["metadata"]["provider"]
    rec = LLMCassetteRecorder(path, mode=CassetteMode.REPLAY, provider=provider)
    for request, response in list(rec._interactions):
        # The same request finds its recording, through the same matching as replay (key, then request comparison).
        assert rec.lookup(request) is not None
    result = rec.to_execution_result()
    read = result.to_dict()
    read.pop("duration_ms", None)  # how long this replay took, not what the cassette holds
    return {"result": read, "trace": [[e.kind, e.name] for e in Trace.from_result(result)]}


def test_there_is_a_cassette_for_each_format():
    versions = {path.name.split("-", 1)[0] for path in CASSETTES}
    assert {"v0_1_0", "v0_2_0", "v0_3_0", "v0_5_0", "v0_6_0", "v0_7_0", "v0_8_0", "v0_11_0", "v0_13_0", "v0_14_0"} <= versions


@pytest.mark.parametrize("path", CASSETTES, ids=[p.stem for p in CASSETTES])
def test_an_old_cassette_reads_as_it_did(path: Path):
    expected = HERE / "expected" / f"{path.stem}.json"
    # A tool call recorded without an id gets one on replay, numbered per process: renumber them in order.
    text, ids = json.dumps(_reading(path), default=str, sort_keys=True), {}
    reading = json.loads(re.sub(r"_replayed_[0-9a-f]+_\d+", lambda m: ids.setdefault(m.group(0), f"_replayed_{len(ids)}"), text))
    if os.environ.get("AGENTVERIFY_WRITE_COMPAT"):
        expected.parent.mkdir(exist_ok=True)
        expected.write_text(json.dumps(reading, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    assert reading == json.loads(expected.read_text(encoding="utf-8"))
    assert reading["result"]["steps"], "a cassette that reads as no steps checks nothing"
