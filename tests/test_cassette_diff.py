"""Tests for comparing cassettes offline (cassette_diff, agentverify diff)."""

from __future__ import annotations

import json

import pytest
from unittest.mock import patch

from agentverify.cassette.adapters.base import NormalizedRequest, NormalizedResponse
from agentverify.cassette.diff import cassette_diff
from agentverify.cassette.io import save_cassette
from agentverify.cli import main


def _cassette(path, *, now="09:00", answer="Sunny", city="Tokyo", turns=2, temperature=0.2, version="gpt-x-1"):
    history = [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": json.dumps({"city": city})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"temp": 21, "now": now})},
    ]
    interactions = [
        (NormalizedRequest(messages=history[:1], model="gpt-x", parameters={"temperature": temperature}), NormalizedResponse(tool_calls=[{"name": "get_weather", "arguments": json.dumps({"city": city})}], raw_metadata={"model": version})),
        (NormalizedRequest(messages=history, model="gpt-x", parameters={"temperature": temperature}), NormalizedResponse(content=answer, raw_metadata={"model": version})),
    ][:turns]
    save_cassette(path, interactions, provider="openai")
    return path


def test_the_same_cassette_has_no_differences(tmp_path):
    a = _cassette(tmp_path / "a.yaml")
    assert cassette_diff(a, a, full=True) == []
    unversioned = _cassette(tmp_path / "u.yaml", version="")
    assert cassette_diff(unversioned, unversioned, full=True) == []


def test_by_default_only_what_drift_compares(tmp_path):
    a = _cassette(tmp_path / "a.yaml")
    b = _cassette(tmp_path / "b.json", now="10:00", answer="Rainy", temperature=0.7)
    assert cassette_diff(a, b) == [
        "request[0].parameters.temperature",
        "request[1].message[2](tool).tool_result[0](get_weather).now",
        "request[1].parameters.temperature",
    ]
    assert cassette_diff(a, b, ignore=["request[*].message[*].tool_result[*].now", "*.temperature"]) == []


def test_everything_adds_request_and_response_texts(tmp_path):
    a = _cassette(tmp_path / "a.yaml")
    b = _cassette(tmp_path / "b.yaml", answer="Rainy", city="Kyoto", version="gpt-x-2")
    assert cassette_diff(a, b) == []
    assert cassette_diff(a, b, full=True) == [
        "response[0].model",
        "response[0].tool_call[0](get_weather).arguments.city",
        "request[1].message[1](assistant).tool_call[0](get_weather).arguments.city",
        "response[1].model",
        "response[1].text",
    ]


def test_a_different_number_of_interactions(tmp_path):
    a = _cassette(tmp_path / "a.yaml")
    b = _cassette(tmp_path / "b.yaml", turns=1)
    assert cassette_diff(a, b) == ["interactions (count 2 → 1)"]


def test_the_command(tmp_path, capsys):
    a = _cassette(tmp_path / "a.yaml")
    b = _cassette(tmp_path / "b.yaml", answer="Rainy")
    assert main(["diff", str(a), str(a)]) == 0
    assert capsys.readouterr().out == "no differences\n"
    assert main(["diff", str(a), str(b)]) == 0
    assert main(["diff", "--all", str(a), str(b)]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "response[1].text"
    assert main(["diff", "--all", "--ignore", "response[*].text", str(a), str(b)]) == 0


def test_the_command_reports_a_missing_file(tmp_path, capsys):
    assert main(["diff", str(tmp_path / "none.yaml"), str(tmp_path / "none.yaml")]) == 2
    assert capsys.readouterr().err.startswith("agentverify diff: ")


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.startswith("agentverify ")


def test_power_from_a_results_file(tmp_path, capsys):
    results = tmp_path / "r.jsonl"
    rows = [
        {"type": "run", "test": "t.py::a", "run": 1, "outcome": "passed"},
        {"type": "summary", "test": "t.py::a", "assertion": None, "tag": None, "rate": 0.9},
        {"type": "summary", "test": "t.py::b", "assertion": None, "tag": None, "rate": 0.5},
        {"type": "summary", "test": "t.py::a", "assertion": "assert_final_output#1", "tag": "content", "rate": 1.0},
        {"type": "summary", "test": "t.py::a", "assertion": "assert_tool_calls#1", "tag": None, "rate": 0.9},
    ]
    results.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert main(["power", str(results), "--every", "7d", "--runs", "1", "--runs", "10", "--horizon", "90d", "--test", "::a"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "expected time to find a failure (in brackets: the chance to miss it in 90d); -: no failure seen",
        "                                   failure rate  every 7d x1  every 7d x10",
        "t.py::a                                   10.0%  66.5d (28%)     7.2d (0%)",
        "  assert_final_output#1 [content]          0.0%            -             -",
        "  assert_tool_calls#1                     10.0%  66.5d (28%)     7.2d (0%)",
    ]
    assert main(["power", "--failure-rate", "0.5", "--json"]) == 0
    [line] = capsys.readouterr().out.splitlines()
    assert json.loads(line)["schedules"][0]["expected_delay_days"] == 45.0
    assert main(["power", "--failure-rate", "0.5"]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == ["       failure rate  every 30d x1", "given         50.0%         45.0d"]


def test_power_needs_a_rate(capsys):
    assert main(["power"]) == 2
    assert "give a results file" in capsys.readouterr().err
    assert main(["power", "--failure-rate", "2"]) == 2


def test_the_command_reports_bad_files(tmp_path, capsys):
    broken = tmp_path / "broken.yaml"
    broken.write_text("interactions: [\n")
    a = _cassette(tmp_path / "a.yaml")
    assert main(["diff", str(a), str(broken)]) == 2
    results = tmp_path / "r.jsonl"
    results.write_text('{"type": "summary"}\n')
    assert main(["power", str(results)]) == 2


def test_version_from_a_source_tree(capsys):
    from importlib.metadata import PackageNotFoundError

    with patch("importlib.metadata.version", side_effect=PackageNotFoundError):
        with pytest.raises(SystemExit):
            main(["--version"])
    assert capsys.readouterr().out == "agentverify (not installed)\n"


def test_by_default_what_request_matching_compares_too(tmp_path):
    def cassette(path, system, unit, question, model):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"unit": {"enum": [unit]}}}}}]
        history = [{"role": "user", "content": question}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": "21"}]}]
        save_cassette(path, [(NormalizedRequest(messages=history, model=model, tools=tools, parameters={"system": system}), NormalizedResponse(content="ok"))], provider="anthropic")
        return path

    a = cassette(tmp_path / "a.yaml", "Be brief.", "c", "Weather?", "m-1")
    b = cassette(tmp_path / "b.yaml", "Be kind.", "f", "Weather now?", "m-2")
    assert cassette_diff(a, b) == [
        "request[0].message[0](user).text",
        "request[0].model",
        "request[0].system",
        "request[0].tool[get_weather].schema.properties.unit.enum[0]",
    ]
    assert cassette_diff(a, b, ignore=["request[*].system", "request[*].model"]) == ["request[0].message[0](user).text", "request[0].tool[get_weather].schema.properties.unit.enum[0]"]
    no_model = cassette(tmp_path / "c.yaml", "Be brief.", "c", "Weather?", "")
    assert cassette_diff(no_model, no_model) == []


def test_a_system_or_developer_message_and_only_the_users_text(tmp_path):
    def cassette(path, system, image_type):
        messages = [{"role": "system", "content": system}, {"role": "developer", "content": system}, {"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "image", "source": {"media_type": image_type}}]}]
        save_cassette(path, [(NormalizedRequest(messages=messages, model="m"), NormalizedResponse(content="ok"))], provider="openai")
        return path

    a, b = cassette(tmp_path / "a.yaml", "Be brief.", "image/png"), cassette(tmp_path / "b.yaml", "Be kind.", "image/jpeg")
    assert cassette_diff(a, b) == ["request[0].message[0](system).text", "request[0].message[1](developer).text"]
