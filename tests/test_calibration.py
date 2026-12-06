"""Tests for judge calibration (calibrate_judge) and the statistics behind it."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agentverify import CalibrationReport, JudgePair, calibrate_judge
from agentverify.stats import cohen_kappa


def _pairs():
    return [
        JudgePair("ok-1", "bad-1", kind="stale", shown="answer", answer_changed=False, human_original=False, human_mutated=True),
        JudgePair("ok-2", "bad-2", kind="stale", shown="trajectory", answer_changed=True, human_original=False, human_mutated=True),
        JudgePair("ok-3", "bad-3", kind="swap", shown="trajectory"),
        JudgePair("bad-but-ok-4", "ok-looking-4", kind="swap", shown="answer", answer_changed=False, human_original=True, human_mutated=False),
    ]


def judge(text):
    return "bad" in text


def test_rates_by_group_and_kappa():
    report = calibrate_judge(_pairs(), judge)
    assert isinstance(report, CalibrationReport)
    overall = report.overall
    assert (overall.pairs, overall.observations, overall.original_flagged, overall.mutated_flagged) == (4, 4, 1, 3)
    assert (overall.false_flag_rate, overall.recall, overall.discrimination) == (0.25, 0.75, 0.5)
    assert report.by_kind["stale"].recall == 1.0 and report.by_kind["swap"].discrimination == 0.0
    assert set(report.by_shown) == {"answer", "trajectory"} and set(report.by_answer_changed) == {"false", "true", "unknown"}
    assert report.kappa == 1.0 and report.human_observations == 6 and report.calls == 8
    data = report.to_dict()
    assert data["overall"]["recall_interval"][1] <= 1 and data["kappa"] == 1.0 and data["by_kind"]["swap"]["pairs"] == 2
    table = str(report)
    assert "kind=stale" in table and "Cohen's kappa with people: 1.00 (6 verdicts)" in table and "judge calls: 8" in table


def test_repeats_count_every_call_and_max_calls_is_checked_first():
    calls = []

    def flaky(text):
        calls.append(text)
        return len(calls) % 2 == 0

    report = calibrate_judge(_pairs()[:1], flaky, repeats=3)
    assert report.overall.observations == 3 and report.calls == 6 and report.overall.mutated_flagged == 3
    assert report.overall.recall == 1.0 and report.overall.false_flag_rate == 0.0
    with pytest.raises(ValueError, match=r"needs 8 judge calls .* more than max_calls=7"):
        calibrate_judge(_pairs()[:1], judge, repeats=4, max_calls=7)
    with pytest.raises(ValueError, match="repeats must be at least 1"):
        calibrate_judge(_pairs(), judge, repeats=0)
    assert len(calls) == 6


def test_no_people_no_kappa_and_no_pairs():
    report = calibrate_judge([JudgePair("a", "bad")], judge)
    assert report.kappa is None and "kappa" not in str(report)
    empty = calibrate_judge([], judge)
    assert (empty.overall.false_flag_rate, empty.overall.recall, empty.overall.discrimination) == (0.0, 0.0, 0.0)


def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, False, False]) == pytest.approx(0.5)
    assert cohen_kappa([True, True], [True, True]) == 1.0
    assert cohen_kappa([True, False], [False, True]) == -1.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_judge_calls_are_recorded_and_replayed(tmp_path):
    openai = pytest.importorskip("openai")
    import openai.resources.chat.completions as completions

    from agentverify.cassette.adapters.base import NormalizedResponse
    from agentverify.cassette.adapters.openai import OpenAIAdapter
    from agentverify.models import TokenUsage

    def live(self, **kwargs):
        text = kwargs["messages"][0]["content"]
        return OpenAIAdapter().denormalize_response(NormalizedResponse(content="FLAG" if "bad" in text else "OK", token_usage=TokenUsage(10, 1) if "bad" in text else None))

    def model_judge(run):
        client = openai.OpenAI(api_key="k", max_retries=0)
        answer = client.chat.completions.create(model="judge-model", messages=[{"role": "user", "content": run}])
        return answer.choices[0].message.content == "FLAG"

    with patch.object(completions.Completions, "create", new=live):
        recorded = calibrate_judge([JudgePair("ok", "bad")], model_judge, judge_cassettes=tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pair-0-mutated-0.yaml", "pair-0-original-0.yaml"]
    with patch.object(completions.Completions, "create", side_effect=AssertionError("called the model")):
        replayed = calibrate_judge([JudgePair("ok", "bad")], model_judge, judge_cassettes=tmp_path)
    assert recorded.to_dict() == replayed.to_dict()
    assert (replayed.overall.discrimination, replayed.input_tokens, replayed.output_tokens) == (1.0, 10, 1)

    def silent_judge(run):
        return False  # calls no model: nothing recorded, no tokens

    assert calibrate_judge([JudgePair("ok", "bad")], silent_judge, judge_cassettes=tmp_path / "none").input_tokens == 0


def test_detection_power():
    from datetime import timedelta

    from agentverify.stats import detection_power, parse_duration

    power = detection_power(0.1, "7d", runs=10, horizon="90d")
    assert round(power.per_check, 4) == 0.6513 and power.expected_delay == timedelta(days=7) * (1 / power.per_check - 0.5)
    assert power.miss_probability == pytest.approx((1 - power.per_check) ** 12)
    assert detection_power(0.0, timedelta(days=1)).expected_delay is None
    assert detection_power(0.5, "12h").to_dict() == {"p": 0.5, "every_days": 0.5, "runs": 1, "per_check": 0.5, "expected_delay_days": 0.75, "horizon_days": None, "miss_probability": None}
    assert parse_duration("2w") == timedelta(days=14)
    for bad in [dict(p=-0.1, every="1d"), dict(p=0.1, every="1d", runs=0), dict(p=0.1, every="0d"), dict(p=0.1, every="soon")]:
        with pytest.raises(ValueError):
            detection_power(**bad)
