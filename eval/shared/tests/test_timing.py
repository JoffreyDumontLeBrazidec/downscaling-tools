"""The timing record: stages, laps, the JSON line, and that it never fails a run."""
import json

import pytest

from eval.shared import timing


@pytest.fixture(autouse=True)
def _clean():
    timing.reset()
    yield
    timing.reset()


def test_stage_records_nesting_and_failure():
    with timing.stage("outer"):
        with timing.stage("inner"):
            pass
    with pytest.raises(ValueError):
        with timing.stage("bad"):
            raise ValueError("x")
    recs = {r["stage"]: r for r in timing.records()}
    assert recs["inner"]["depth"] == 1 and recs["outer"]["depth"] == 0
    assert recs["outer"]["ok"] and not recs["bad"]["ok"]
    assert "bad (FAILED)" in timing.table()
    assert timing.seconds_of("outer") >= timing.seconds_of("inner") >= 0.0


def test_lap_closes_the_previous_one():
    for name in ("a", "b"):
        timing.lap(name)
    timing.lap(None)
    timing.lap(None)   # closing twice adds nothing
    assert [r["stage"] for r in timing.records()] == ["a", "b"]


def test_finish_appends_one_json_line(tmp_path, monkeypatch):
    target = tmp_path / "sub" / "t.jsonl"
    monkeypatch.setenv("EVAL_TIMINGS", str(target))
    for _ in range(2):
        with timing.stage("total: x"):
            timing.lap("open lap")
        timing.finish("x", ["x", "--flag"])
        timing.reset()
    lines = [json.loads(line) for line in target.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["command"] == "x" and lines[0]["argv"] == ["x", "--flag"]
    assert {r["stage"] for r in lines[0]["stages"]} == {"total: x", "open lap"}


def test_finish_never_raises(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("EVAL_TIMINGS", str(blocker / "t.jsonl"))   # parent is a file: cannot be written
    with timing.stage("s"):
        pass
    timing.finish("x", [])


def test_cli_main_logs_timings(monkeypatch, tmp_path):
    from eval.cli import main

    target = tmp_path / "t.jsonl"
    monkeypatch.setenv("EVAL_TIMINGS", str(target))
    main(["list"])
    line = json.loads(target.read_text().splitlines()[-1])
    assert line["command"] == "list" and line["stages"][-1]["stage"] == "total: list"
