"""eval.cli obs score: the obs_points runner without a lane or host. Its tables equal a direct runner.run call with
the same block (what the docs kits did by hand), the quaver preset resolves to the conformity-test settings, and
--set / --add-region compose as documented."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from eval.evaluators import obs_points
from eval.evaluators.obs_points.core.presets import QUAVER_DOMAINS, build_config, parse_region, parse_sets
from eval.evaluators.obs_points.runner import DEFAULT_REGIONS, resolve_config
from eval.evaluators.obs_points.tests.test_obs_points import _cache, _pred

CODE_ROOT = Path(__file__).resolve().parents[4]


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "eval.cli", "obs", "score", *args], capture_output=True, text=True,
                          cwd=CODE_ROOT)


def test_quaver_preset_is_the_conformity_test_block():
    c = resolve_config(build_config("quaver"))
    assert c["regions"] == {"all": None, **QUAVER_DOMAINS}
    assert (c["weighting"], c["density_population"], c["station_set"]) == ("station_density", "all", "per_row")
    assert c["radii"] == (0.0,) and c["seeps"] is False and c["height_classes"] == {} and c["box_edge_deg"] == 0.0
    assert c["lapse_rate"] == 0.0065 and c["min_stations"] == 30


def test_lane_preset_is_the_evaluator_default_and_sets_and_regions_compose():
    assert resolve_config(build_config("lane")) == resolve_config({})
    c = build_config("lane", parse_sets(["radii=[0]", "seeps=false", "input_height_column=h_o320_eefh"]),
                     ["box_inner=11,69,-79,39", "globe=all"], dates=["20230101"], steps=[24])
    assert c["radii"] == [0] and c["seeps"] is False and c["input_height_column"] == "h_o320_eefh"
    assert c["regions"] == {**DEFAULT_REGIONS, "box_inner": [11.0, 69.0, -79.0, 39.0], "globe": None}
    assert c["dates"] == ["20230101"] and c["steps"] == [24]
    q = build_config("quaver", add_regions=["x=0,10,0,10"])
    assert q["regions"] == {"all": None, **QUAVER_DOMAINS, "x": [0.0, 10.0, 0.0, 10.0]}
    assert "x" not in build_config("quaver")["regions"]          # presets are copied, never mutated
    with pytest.raises(ValueError):
        parse_region("bad=10,0,0,10")
    with pytest.raises(ValueError):
        build_config("nope")


def test_obs_score_equals_a_direct_runner_call(tmp_path):
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    block = {"max_km": 100.0, "min_stations": 20, "radii": [0], "regions": {"all": None, "north": [45, 60, -20, 20]}}
    direct = obs_points.run(pred, {}, {**block, "cache": str(cache)}, output_dir=tmp_path / "direct", run_label="GOOD")
    r = _cli("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "cli"),
             "--set", "max_km=100", "--set", "min_stations=20", "--set", "radii=[0]",
             "--set", "regions={all: null}", "--add-region", "north=45,60,-20,20", "--no-plot")
    assert r.returncode == 0, r.stderr
    for name in ("scores_per_date.csv", "summary.csv", "paired.csv"):
        a = pd.read_csv(Path(direct) / name)
        b = pd.read_csv(tmp_path / "cli" / name)
        pd.testing.assert_frame_equal(a, b)
    meta = json.loads((tmp_path / "cli" / "run_meta.json").read_text())
    assert meta["obs_score"]["preset"] == "lane" and meta["obs_score"]["add_region"] == ["north=45,60,-20,20"]


def test_obs_score_dry_run_and_bad_input(tmp_path):
    r = _cli("--predictions-dir", str(tmp_path), "--cache", str(tmp_path), "--out", str(tmp_path / "o"),
             "--preset", "quaver", "--set", "input_height_column=h_o320_eefo_48r1", "--dry-run")
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)["obs_points"]
    assert got["input_height_column"] == "h_o320_eefo_48r1" and got["regions"]["n.hem"] == [20.0, 90.0, -180.0, 180.0]
    r = _cli("--predictions-dir", str(tmp_path), "--cache", str(tmp_path), "--out", str(tmp_path / "o"),
             "--set", "oops", "--dry-run")
    assert r.returncode != 0 and "KEY=VALUE" in r.stderr


def test_set_refuses_unknown_keys_wraps_scalars_and_presets_stay_untouched():
    """Fable review of PR 81: --set vars=tp became ['t', 'p'], dates=20250701 a TypeError, radius=0 was ignored."""
    c = build_config("lane", parse_sets(["vars=tp", "dates=20250701", "steps=24"]))
    assert c["vars"] == ["tp"] and c["dates"] == ["20250701"] and c["steps"] == ["24"]
    assert resolve_config(c)["dates"] == ["20250701"]
    with pytest.raises(ValueError, match="not an obs_points key"):
        build_config("lane", parse_sets(["radius=0"]))
    q = build_config("quaver")
    q["regions"]["europe"][0] = -99.0
    assert QUAVER_DOMAINS["europe"][0] == 35.0 and build_config("quaver")["regions"]["europe"][0] == 35.0


def test_overwrite_moves_the_old_output_aside(tmp_path):
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale_figure.png").write_text("old")
    args = ["--predictions-dir", str(pred), "--cache", str(cache), "--out", str(out), "--set", "max_km=100",
            "--set", "min_stations=20", "--set", "radii=[0]", "--no-plot"]
    r = _cli(*args)
    assert r.returncode != 0                                   # non-empty --out without --overwrite
    r = _cli(*args, "--overwrite")
    assert r.returncode == 0, r.stderr
    assert not (out / "stale_figure.png").exists() and (out / "scores_per_date.csv").exists()
    aside = [p for p in tmp_path.iterdir() if p.name.startswith("out.replaced-")]
    assert len(aside) == 1 and (aside[0] / "stale_figure.png").read_text() == "old"


def test_strip_off_is_refused_on_predictions_with_the_edge_artefact(tmp_path):
    """Fable review of PR 81: evaluate gates obs_points when box_edge_deg <= 0 and the predictions carry the slot-head
    edge artefact; obs score (quaver preset: box_edge_deg 0) must do the same."""
    import numpy as np

    from eval.shared.edge_strip import edge_distance_deg
    from eval.shared.tests.test_edge_strip import _grid, _write

    lat, lon = _grid()
    de = edge_distance_deg(lat, lon)
    rng = np.random.default_rng(0)
    pred = tmp_path / "pred"
    pred.mkdir()
    for d in range(4):
        tp = rng.uniform(0, 50, (3, lat.size))
        tp[:, np.flatnonzero(de < 0.1)[:5]] = 830.0
        _write(pred / f"predictions_2023010{d + 1}_step024.nc", lat, lon, tp)
    r = _cli("--predictions-dir", str(pred), "--cache", str(tmp_path), "--out", str(tmp_path / "o"),
             "--preset", "quaver")
    assert r.returncode != 0 and "box-edge artefact" in r.stderr


def test_set_comma_lists_empty_values_and_bad_values_are_usage_errors(tmp_path):
    """Second Fable review: --set steps=24,48 and vars= gave tracebacks; bad mappings too."""
    c = build_config("lane", parse_sets(["steps=24,48", "vars=tp,2t", "radii=0"]))
    assert c["steps"] == ["24", "48"] and resolve_config(c)["steps"] == [24, 48] and c["vars"] == ["tp", "2t"]
    assert "vars" not in build_config("lane", parse_sets(["vars=tp", "vars="]))
    for bad in ("regions=europe", "box_edge_deg=abc", "weighting=nope"):
        r = _cli("--predictions-dir", str(tmp_path), "--cache", str(tmp_path), "--out", str(tmp_path / "o"),
                 "--set", bad, "--dry-run")
        assert r.returncode != 0 and "Traceback" not in r.stderr and "obs score:" in r.stderr, bad


def test_overwrite_never_moves_inputs_or_moves_before_the_inputs_are_checked(tmp_path):
    """Second Fable review: --overwrite renamed an --out that held the predictions, and moved --out before a bad
    --cache failed."""
    cache = _cache(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    pred = _pred(run, "predictions", 1.0, 0)
    (run / "old.txt").write_text("x")
    r = _cli("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(run), "--overwrite", "--no-plot")
    assert r.returncode != 0 and "inside --out" in r.stderr and (run / "old.txt").exists()
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.txt").write_text("x")
    r = _cli("--predictions-dir", str(pred), "--cache", str(tmp_path / "missing"), "--out", str(out),
             "--overwrite", "--no-plot")
    assert r.returncode != 0 and "Traceback" not in r.stderr and (out / "old.txt").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("out.replaced-")]


def test_env_override_scores_artefact_files(tmp_path):
    import os

    import numpy as np

    from eval.shared.edge_strip import edge_distance_deg
    from eval.shared.tests.test_edge_strip import _grid, _write

    lat, lon = _grid()
    de = edge_distance_deg(lat, lon)
    pred = tmp_path / "pred"
    pred.mkdir()
    for d in range(4):
        tp = np.full((3, lat.size), 5.0)
        tp[:, np.flatnonzero(de < 0.1)[:5]] = 830.0
        _write(pred / f"predictions_2023010{d + 1}_step024.nc", lat, lon, tp)
    env = dict(os.environ, EVAL_ALLOW_EDGE_ARTEFACT="1")
    r = subprocess.run([sys.executable, "-m", "eval.cli", "obs", "score", "--predictions-dir", str(pred), "--cache",
                        str(tmp_path), "--out", str(tmp_path / "o"), "--preset", "quaver", "--no-plot"],
                       capture_output=True, text=True, cwd=CODE_ROOT, env=env)
    assert "CONTAMINATED" in r.stderr and "edge stations would be contaminated" not in r.stderr
    # strip on (lane preset, box_edge_deg default 1): no gate
    r = _cli("--predictions-dir", str(pred), "--cache", str(tmp_path), "--out", str(tmp_path / "o2"), "--no-plot")
    assert "box-edge artefact" not in r.stderr


_SMALL = ["--set", "max_km=100", "--set", "min_stations=20", "--set", "radii=[0]", "--no-plot"]


def _main(*args):
    from eval.cli import main
    main(["obs", "score", *args])


def test_a_failed_run_leaves_out_untouched(tmp_path, monkeypatch):
    """Third Fable review: --overwrite moved --out before the run, so a run that failed on its content (no prediction
    for --dates, a bad height column, ...) left the old tables moved aside and nothing in their place."""
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.txt").write_text("x")
    with pytest.raises(SystemExit, match="no prediction file"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(out), "--overwrite",
              "--dates", "20990101", *_SMALL)

    def boom(*a, output_dir, **k):
        Path(output_dir).mkdir(parents=True)
        (Path(output_dir) / "partial.csv").write_text("p")
        raise KeyError("model_height_column")

    monkeypatch.setattr(obs_points, "run", boom)
    with pytest.raises(SystemExit, match="unchanged"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(out), "--overwrite", *_SMALL)
    assert (out / "old.txt").exists() and not (out / "partial.csv").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("out.replaced-")]
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".out.obs-score-")]   # kept, never deleted


def test_out_dot_and_a_cache_symlinked_inside_out(tmp_path, monkeypatch):
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    out = tmp_path / "o"
    out.mkdir()
    monkeypatch.chdir(out)
    _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", ".", *_SMALL)
    assert (out / "summary.csv").exists()
    inode, mode = out.stat().st_ino, out.stat().st_mode
    _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", ".", "--overwrite", *_SMALL)
    # fourth Fable review: the --out directory itself stays (a shell inside it sees the new tables), with its mode
    assert out.stat().st_ino == inode and out.stat().st_mode == mode and Path("summary.csv").exists()
    aside = [p for p in tmp_path.iterdir() if p.name.startswith("o.replaced-")]
    assert len(aside) == 1 and (aside[0] / "summary.csv").exists()
    monkeypatch.chdir(tmp_path)
    (out / "cachelink").symlink_to(cache, target_is_directory=True)
    _main("--predictions-dir", str(pred), "--cache", str(out / "cachelink"), "--out", str(out), "--overwrite",
          *_SMALL)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["obs_score"]["cache"] == str(cache.resolve()) and (out / "summary.csv").exists()
    assert len([p for p in tmp_path.iterdir() if p.name.startswith("o.replaced-")]) == 2   # same second: -2 suffix


def test_edge_scan_crash_and_env_override_are_recorded(tmp_path, monkeypatch):
    import eval.shared.edge_strip as es

    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)

    def crash(_):
        raise OSError("unreadable")

    monkeypatch.setattr(es, "scan_edge_artefact", crash)
    _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "a"),
          "--set", "box_edge_deg=0", *_SMALL)
    edge = json.loads((tmp_path / "a" / "run_meta.json").read_text())["obs_score"]["edge"]
    assert edge["scan"]["detail"].startswith("scan failed") and edge["box_edge_deg"] == 0.0
    monkeypatch.setattr(es, "scan_edge_artefact", lambda _: {"checked": 4, "artefact": True, "detail": "x"})
    with pytest.raises(SystemExit, match="box-edge artefact"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "b"),
              "--set", "box_edge_deg=0", *_SMALL)
    monkeypatch.setenv("EVAL_ALLOW_EDGE_ARTEFACT", "1")
    _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "b"),
          "--set", "box_edge_deg=0", *_SMALL)
    edge = json.loads((tmp_path / "b" / "run_meta.json").read_text())["obs_score"]["edge"]
    assert edge["allowed_by_env"] is True and edge["scan"]["artefact"] is True


def test_empty_set_turns_a_mapping_or_switch_off_and_anything_else_back_to_default():
    c = build_config("quaver", parse_sets(["height_classes=", "seeps=", "radii=", "density_population=",
                                           "tp_obs_var="]))
    r = resolve_config(c)
    assert r["height_classes"] == {} and r["seeps"] is False and "radii" not in c
    assert r["density_population"] == "all" and r["tp_obs_var"] == "tp"     # not the text "None"


def test_set_steps_text_run_label_and_refused_cache():
    """Fourth Fable review: --set steps=024 was YAML octal (step 20); --set run_label titled only the figures;
    --set cache was silently overridden by --cache."""
    assert build_config("lane", parse_sets(["steps=024"]))["steps"] == ["024"]
    assert resolve_config(build_config("lane", parse_sets(["steps=024,048", "dates=20250701"]))) ["steps"] == [24, 48]
    assert build_config("lane", parse_sets(["steps=[24]"]))["steps"] == ["24"]
    assert resolve_config(build_config("lane", parse_sets(["steps=[024, '048']"])))["steps"] == [24, 48]
    with pytest.raises(ValueError, match="names no value"):
        build_config("lane", parse_sets(["dates=[]"]))
    with pytest.raises(ValueError, match="not an obs_points key"):
        build_config("lane", parse_sets(["cache=/x"]))


def test_run_label_set_and_out_that_is_a_file(tmp_path):
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "o"),
          "--set", "run_label=FOO", *_SMALL)
    assert json.loads((tmp_path / "o" / "run_meta.json").read_text())["run_label"] == "FOO"
    (tmp_path / "afile").write_text("x")
    with pytest.raises(SystemExit, match="is a file"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "afile"), *_SMALL)
    with pytest.raises(SystemExit, match="obs score:"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "x"),
              "--set", "min_stations=.inf", "--dry-run")


def test_a_failed_swap_puts_everything_back(tmp_path, monkeypatch):
    """Fifth Fable review: one entry of --out that cannot move (a colleague's folder) left --out half emptied."""
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    out = tmp_path / "out"
    (out / "m_colleague").mkdir(parents=True)
    for name in ("a_old.csv", "z_old.csv"):
        (out / name).write_text("old")
    real = Path.rename

    def rename(self, target):
        if self.name == "m_colleague":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(SystemExit, match="is as it was"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(out), "--overwrite", *_SMALL)
    assert sorted(p.name for p in out.iterdir()) == ["a_old.csv", "m_colleague", "z_old.csv"]
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("out.replaced-")]
    work = [p for p in tmp_path.iterdir() if p.name.startswith(".out.obs-score-")]
    assert len(work) == 1 and (work[0] / "summary.csv").exists()     # the finished tables, kept


def test_work_folder_errors_labels_dates_and_text_keys(tmp_path, capsys):
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    (tmp_path / "afile").write_text("x")
    with pytest.raises(SystemExit, match="cannot create the work folder"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "afile" / "sub"),
              *_SMALL)
    _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "o"), "--run-label", "A",
          "--set", "run_label=B", *_SMALL)
    assert json.loads((tmp_path / "o" / "run_meta.json").read_text())["run_label"] == "A"
    capsys.readouterr()
    _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "x"),
          "--set", "run_label=2026-12-08", "--set", "regions={a: 2026-12-08}", "--dry-run")
    assert json.loads(capsys.readouterr().out)["obs_points"]["regions"]["a"] == "2026-12-08"
    assert build_config("lane", parse_sets(["run_label=2026-12-08"]))["run_label"] == "2026-12-08"
    assert build_config("lane", parse_sets(["dates=20230101, 20230111"]))["dates"] == ["20230101", "20230111"]
    with pytest.raises(SystemExit, match="weighting"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(tmp_path / "x"),
              "--set", "weighting=off", "--dry-run")


def test_empty_lists_and_paths_and_inputs_linked_into_out_are_refused(tmp_path):
    """Sixth Fable review: --dates , scored every date; --out "" meant the current directory; prediction files
    linked from inside --out were moved aside by --overwrite."""
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    base = ["--predictions-dir", str(pred), "--cache", str(cache)]
    for extra in (["--dates", ","], ["--steps", " "], ["--set", "dates=,"], ["--out", ""]):
        args = [*base, *(["--out", str(tmp_path / "o")] if "--out" not in extra else []), *extra, *_SMALL]
        with pytest.raises(SystemExit, match="obs score:"):
            _main(*args)
    store = tmp_path / "store"
    store.mkdir()
    farm = tmp_path / "farm"
    farm.mkdir()
    for f in pred.glob("predictions_*.nc"):
        f.rename(store / f.name)
        (farm / f.name).symlink_to(store / f.name)
    with pytest.raises(SystemExit, match="lies inside --out"):
        _main("--predictions-dir", str(farm), "--cache", str(cache), "--out", str(store), "--overwrite", *_SMALL)
    assert all(p.resolve().exists() for p in farm.iterdir())


def test_a_double_fault_never_overwrites_a_table(tmp_path, monkeypatch):
    """Sixth Fable review: when a new table could not go back to the work folder, the old one of the same name was
    renamed over it."""
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    out = tmp_path / "out"
    out.mkdir()
    (out / "paired.csv").write_text("old")
    real = Path.rename

    def rename(self, target):
        target = Path(target)
        if self.name == "run_meta.json" and target.parent == out:
            raise PermissionError(13, "forward fails", str(self))
        if self.name == "paired.csv" and self.parent == out and target.parent.name.startswith(".out.obs-score-"):
            raise PermissionError(13, "back fails", str(self))
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(SystemExit, match="could not be fully undone"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(out), "--overwrite", *_SMALL)
    aside = [p for p in tmp_path.iterdir() if p.name.startswith("out.replaced-")]
    assert (out / "paired.csv").read_text() != "old" and (aside[0] / "paired.csv").read_text() == "old"


def test_out_inside_the_cache_can_be_rerun(tmp_path):
    """Seventh Fable review: --out <cache>/scores was refused on the --overwrite rerun (the cache listed it)."""
    cache = _cache(tmp_path)
    pred = _pred(tmp_path, "GOOD", 1.0, 0)
    for extra in ([], ["--overwrite"]):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(cache / "scores"), *extra, *_SMALL)
    assert (cache / "scores" / "summary.csv").exists()
    (cache / "analysis").mkdir()
    (cache / "analysis" / "an_2025070112_O1280.grib").write_text("g")
    with pytest.raises(SystemExit, match="lies inside --out"):
        _main("--predictions-dir", str(pred), "--cache", str(cache), "--out", str(cache / "analysis"), "--overwrite",
              *_SMALL)
    assert build_config("lane", parse_sets(["run_label=[ema] vs [raw]"]))["run_label"] == "[ema] vs [raw]"
