"""The six usability findings of Codex review 1 (docs epics/misc/20261208_downscaling_tools_improvements.md s6):
stale spectra reads in the suite, suite pages that exit, judge with no common date, judge "ran" for reused
results, --attach-target before the arguments are checked, contrast with a missing key column."""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.cli import judge
from eval.shared import contrast as core
from eval.suite import runner as suite_runner


# ------------------------------------------------------------------ 1 suite: stale bins.csv

def _touch_pred(d: Path, date: str, step: int, payload: bytes = b"x") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"predictions_{date}_step{step:03d}.nc"
    p.write_bytes(payload)
    return p


def test_spectra_read_key_changes_with_files_and_settings(tmp_path):
    d = tmp_path / "run"
    p = _touch_pred(d, "20240901", 24)
    _touch_pred(d, "20240901", 72)
    cfg = {"steps": [24], "variables": ["tp"], "box": (1, 2, 3, 4), "res_deg": 0.25}
    k0 = suite_runner._spectra_read_key(d, cfg, 24)
    assert [f[0] for f in k0["files"]] == [p.name]                         # only the files at the step
    assert suite_runner._spectra_read_key(d, dict(cfg), 24) == k0
    assert suite_runner._spectra_read_key(d, {**cfg, "res_deg": 0.1}, 24) != k0
    _touch_pred(d, "20240902", 24)
    assert suite_runner._spectra_read_key(d, cfg, 24) != k0                 # a new date
    k1 = suite_runner._spectra_read_key(d, cfg, 24)
    p.write_bytes(b"xy")                                                    # a rewritten file
    assert suite_runner._spectra_read_key(d, cfg, 24) != k1


class _Cases:
    name = "fake"
    spectra_steps = (24,)
    spectra_variables = ("tp",)
    spectra_box = None
    spectra_fine_res_deg = None
    tc = rain = None
    areas = stills = ()
    stills_grid = None


def test_suite_reruns_a_spectra_read_when_the_predictions_change(tmp_path, monkeypatch):
    import eval.evaluators.box_spectra.runner as box
    import eval.suite.pages as pages

    calls = []

    def fake_box_run(d, lane, cfg, *, output_dir, run_label):
        calls.append(run_label)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "bins.csv").write_text(f"read {len(calls)}\n")
        return Path(output_dir)

    monkeypatch.setattr(box, "run", fake_box_run)
    monkeypatch.setattr(pages, "spectra_page", lambda reads, stem, **kw: [])
    d = tmp_path / "A"
    p = _touch_pred(d, "20240901", 24)
    out = tmp_path / "suite"
    suite_runner.build_suite({"A": d}, _Cases(), out, only=["spectra"])
    suite_runner.build_suite({"A": d}, _Cases(), out, only=["spectra"])
    assert calls == ["A"]                                                   # unchanged: reused
    p.write_bytes(b"changed")
    os.utime(p, ns=(time.time_ns(), time.time_ns() + 10**9))
    suite_runner.build_suite({"A": d}, _Cases(), out, only=["spectra"])
    assert calls == ["A", "A"]                                              # changed: read again
    (out / "work" / "spectra" / "A_L024" / suite_runner.READ_KEY).unlink()  # bins.csv from before the key
    suite_runner.build_suite({"A": d}, _Cases(), out, only=["spectra"])
    assert calls == ["A", "A", "A"]


# ------------------------------------------------------------------ 5 suite: a page that exits keeps the manifest

def test_a_page_that_exits_is_skipped_and_the_manifest_is_written(tmp_path, monkeypatch):
    class Cases(_Cases):
        stills = [argparse.Namespace(name="s", date="auto", step=24)]
        stills_grid = None

    def no_date(case, runs, pick):
        raise SystemExit("eval.cli suite: no date at +24 h common to every run (case s)")

    monkeypatch.setattr(suite_runner, "resolve_date", no_date)
    d = tmp_path / "A"
    _touch_pred(d, "20240901", 24)
    rec = suite_runner.build_suite({"A": d}, Cases(), tmp_path / "out", only=["stills"])
    page = rec["pages"][0]
    assert page["files"] == [] and page["note"].startswith("SKIPPED: eval.cli suite: no date")
    assert json.loads((tmp_path / "out" / "suite_manifest.json").read_text())["pages"][0]["page"] == "07"
    assert (tmp_path / "out" / "SUITE.md").exists()


# ------------------------------------------------------------------ 2 judge: no common date

def _judge_args(tmp_path, **kw):
    a = dict(run=f"R={tmp_path / 'r'}", reference=f"F={tmp_path / 'f'}", output_dir=str(tmp_path / "out"),
             step=24, skip="", dates=None)
    a.update(kw)
    return argparse.Namespace(**a)


def test_judge_refuses_two_folders_with_no_common_date(tmp_path, monkeypatch):
    facts = {"r": {"n_files": 2, "dates": ["20240901", "20240902"]},
             "f": {"n_files": 1, "dates": ["20250101"]}}
    monkeypatch.setattr(judge, "file_facts", lambda d, step: facts[Path(d).name])
    with pytest.raises(SystemExit, match="share no start date"):
        judge.run(_judge_args(tmp_path), session=None)


def test_judge_still_refuses_dates_outside_the_common_set(tmp_path, monkeypatch):
    facts = {"r": {"n_files": 2, "dates": ["20240901", "20240902"]},
             "f": {"n_files": 1, "dates": ["20240901"]}}
    monkeypatch.setattr(judge, "file_facts", lambda d, step: facts[Path(d).name])
    with pytest.raises(SystemExit, match="not in both directories"):
        judge.run(_judge_args(tmp_path, dates="20240902"), session=None)


# ------------------------------------------------------------------ 3 judge: ran / reused / skipped

def _status(out: Path, name: str, status: str, detail: str = "", when: datetime | None = None):
    path = out / "evaluators" / "status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    e = {"status": status, "timestamp_utc": (when or datetime.now(timezone.utc)).isoformat()}
    if detail:
        e["detail"] = detail
    data[name] = e
    path.write_text(json.dumps(data))


def test_judge_reports_reused_and_skipped_evaluators(tmp_path, monkeypatch):
    import eval.cli.evaluate as evaluate

    out = tmp_path / "arm"
    marker = out / "evaluators" / "texture" / ".complete"
    marker.parent.mkdir(parents=True)
    marker.write_text("2026-12-01T10:00:00+00:00\n")
    # an entry left by an earlier call must not be read as this call's outcome
    _status(out, "shape", "ran", when=datetime.now(timezone.utc) - timedelta(days=3))

    def fake(pred_dir, lane, names, out_dir, *, overwrite, run_label):
        name = names[0]
        if name == "probabilistic":
            _status(out_dir, name, "ran")
        elif name == "texture":
            _status(out_dir, name, "skipped")                             # .complete present: reused
        elif name == "wind_extremes":
            _status(out_dir, name, "skipped", detail="it needs a host with the cache")   # host mismatch
        elif name == "box_spectra":
            raise RuntimeError("Evaluator failure(s):\n- box_spectra.run: boom")
        # shape: retired / unknown, nothing written

    monkeypatch.setattr(evaluate, "_run_evaluators", fake)
    st = judge.run_evaluators(tmp_path, {}, ["probabilistic", "texture", "wind_extremes", "box_spectra", "shape"],
                              out, "R", overwrite=False)
    assert st["probabilistic"] == "ran"
    assert st["texture"].startswith("reused (complete result of 2026-12-01 10:00 UTC")
    assert st["wind_extremes"] == "skipped: it needs a host with the cache"
    assert st["box_spectra"] == "failed: box_spectra.run: boom"
    assert st["shape"].startswith("not run")


def test_a_declared_evaluator_skipped_for_the_edge_artefact_keeps_its_reason(tmp_path, monkeypatch):
    """The real _run_evaluators: an edge skip of a declared evaluator becomes a failure that names the reason."""
    import eval.cli.evaluate as evaluate

    monkeypatch.setattr(evaluate, "_edge_artefact_gate", lambda p, o: {"artefact": True, "detail": "ring at 2 deg"})
    monkeypatch.delenv("EVAL_ALLOW_EDGE_ARTEFACT", raising=False)
    lane = {"wind_extremes": {"box_edge_deg": 0}}
    out = tmp_path / "arm"
    st = judge.run_evaluators(tmp_path, lane, ["wind_extremes"], out, "R", overwrite=False)
    assert st["wind_extremes"].startswith("failed: wind_extremes: declared but produced no output (box-edge artefact")
    entry = json.loads((out / "evaluators" / "status.json").read_text())["wind_extremes"]
    assert "ring at 2 deg" in entry["detail"]


# ------------------------------------------------------------------ 4 suite: --attach-target after the checks

def _pred_without_y(tmp_path, date, step, n):
    import xarray as xr

    from eval.tests.synthetic_predictions import octahedral_grid, write_predictions_file

    full = write_predictions_file(tmp_path / "full" / f"predictions_{date}_step{step:03d}.nc", members=(1, 2),
                                  seed=step, grids=(octahedral_grid(n), octahedral_grid(n // 2)))
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    with xr.open_dataset(full) as ds:
        ds.drop_vars(["y"]).to_netcdf(run / full.name)
        return run, ds.sizes, list(ds.weather_state.values), ds["y"].isel(sample=0, ensemble_member=0).values


def _truth(truth: Path, date, step, y, states):
    import xarray as xr

    truth.mkdir(exist_ok=True)
    valid = pd.Timestamp(date) + pd.Timedelta(hours=step)
    xr.Dataset({"y": (("grid_point", "weather_state"), y)}, coords={"weather_state": states}).to_netcdf(
        truth / f"truth_{valid:%Y%m%d%H}.nc")


def _has_y(path: Path) -> bool:
    import netCDF4

    with netCDF4.Dataset(str(path)) as d:
        return "y" in d.variables


def test_attach_target_writes_nothing_when_one_truth_file_does_not_fit(tmp_path):
    from eval.suite.target import attach_target

    run, _, states, y = _pred_without_y(tmp_path, "20240901", 24, 24)
    _pred_without_y(tmp_path, "20240901", 48, 24)
    truth = tmp_path / "truth"
    _truth(truth, "20240901", 24, y, states)
    _truth(truth, "20240901", 48, y[:-5], states)                         # wrong point count, second file
    with pytest.raises(ValueError, match="no prediction file was changed"):
        attach_target(run, truth)
    assert not any(_has_y(p) for p in run.glob("predictions_*.nc"))
    import xarray as xr

    xr.Dataset({"y": (("grid_point",), y[:, 0])}).to_netcdf(truth / "truth_2024090300.nc")  # 1-D y, no states
    with pytest.raises(ValueError, match="no prediction file was changed"):
        attach_target(run, truth)
    assert not any(_has_y(p) for p in run.glob("predictions_*.nc"))


def test_attach_target_leaves_files_with_y_untouched(tmp_path):
    from eval.suite.target import attach_target

    run, _, states, y = _pred_without_y(tmp_path, "20240901", 24, 24)
    truth = tmp_path / "truth"
    _truth(truth, "20240901", 24, y, states)
    assert attach_target(run, truth) == {"written": 1, "missing_truth": 0, "already": 0}
    p = run / "predictions_20240901_step024.nc"
    before = p.stat().st_mtime_ns
    time.sleep(0.05)
    assert attach_target(run, truth) == {"written": 0, "missing_truth": 0, "already": 1}
    assert p.stat().st_mtime_ns == before                                  # the spectra read key stays valid


def test_suite_checks_its_arguments_before_attach_target_writes(tmp_path):
    from eval.cli import main

    run, _, states, y = _pred_without_y(tmp_path, "20240901", 24, 24)
    truth = tmp_path / "truth"
    _truth(truth, "20240901", 24, y, states)
    with pytest.raises(SystemExit, match="no case list"):
        main(["suite", "--cases", "no_such_list", "--run", f"A={run}", "--attach-target", str(truth),
              "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match="no such folder"):   # checked only with --attach-target
        main(["suite", "--cases", "o1280_global", "--run", f"A={run}", "--run", f"B={tmp_path / 'typo'}",
              "--attach-target", str(truth), "--out", str(tmp_path / "out")])
    assert not _has_y(run / "predictions_20240901_step024.nc")


# ------------------------------------------------------------------ 6 contrast: missing key column

def test_to_wide_names_the_missing_key_column():
    df = pd.DataFrame({"date": ["1", "2"], "row": ["a", "b"], "fcrps": [1.0, 2.0]})
    with pytest.raises(ValueError, match=r"\['lead'\] not in the table; columns are \['date', 'row', 'fcrps'\]"):
        core.to_wide(df, "row", "fcrps", ["date", "lead"])


def test_contrast_cli_exits_cleanly_on_a_missing_key(tmp_path):
    from eval.cli import main

    csv = tmp_path / "t.csv"
    pd.DataFrame({"date": ["20240901", "20240901"], "row": ["input", "model"], "fcrps": [1.0, 0.9]}).to_csv(
        csv, index=False)
    with pytest.raises(SystemExit, match="contrast: column"):
        main(["contrast", str(csv), "--long", "row:fcrps", "--keys", "date,lead", "--ref", "input"])
