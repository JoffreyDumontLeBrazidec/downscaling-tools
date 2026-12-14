"""Streak / spiral-band texture scores of tc_structure (streaks.py) on synthetic O1280 cyclones."""
import math

import numpy as np
import pytest

from eval.evaluators.tc_structure.core import o1280_points_in_box
from eval.evaluators.tc_structure.streaks import STREAK_COLS, streak_scores


def _storm(clat, clon, spiral_deg=None, noise=0.0, seed=0):
    lat, lon = o1280_points_in_box(clat - 6, clat + 6, clon - 6, clon + 6)
    sgn = 1.0 if clat >= 0 else -1.0
    x = (lon - clon) * 111.2 * math.cos(math.radians(clat))
    y = (lat - clat) * 111.2 * sgn                     # mirrored frame: cyclonic = counter-clockwise
    r = np.maximum(np.hypot(x, y), 1.0)
    th = np.arctan2(y, x)
    vt = np.where(r < 50, 40 * r / 50, 40 * (50 / r) ** 0.6)
    if spiral_deg is not None:
        vt = vt * np.where(r > 80, 1 + 0.25 * np.cos(4 * (th + np.log(r / 100) / math.tan(math.radians(spiral_deg)))), 1.0)
    u, v = -vt * np.sin(th), vt * np.cos(th) * sgn
    if noise:
        rng = np.random.default_rng(seed)
        u = u + noise * rng.standard_normal(u.size)
        v = v + noise * rng.standard_normal(v.size)
    return lat, lon, u, v


@pytest.mark.parametrize("clat", [20.0, -20.0])
def test_spiral_detected_both_hemispheres(clat):
    s = streak_scores(*_storm(clat, 140.0, spiral_deg=15.0), clat, 140.0)
    assert set(s) == set(STREAK_COLS)
    assert s["band_arc"] > 0.85 and s["streak_arc"] > 0.8
    assert 11.0 < s["band_spiral_deg"] < 19.0
    assert 11.0 < s["streak_spiral_deg"] < 19.0


def test_axisymmetric_and_noise_have_no_spiral():
    clean = streak_scores(*_storm(20.0, 140.0), 20.0, 140.0)
    assert abs(clean["band_spiral_deg"]) < 3.0 and clean["band_std_ms"] < 0.3
    noisy = streak_scores(*_storm(20.0, 140.0, noise=3.0), 20.0, 140.0)
    assert 0.4 < noisy["streak_arc"] < 0.6
    assert abs(noisy["streak_spiral_deg"]) < 3.0


def test_missing_points_give_nan_not_error():
    lat, lon, u, v = _storm(20.0, 140.0)
    s = streak_scores(lat[:50], lon[:50], u[:50], v[:50], 20.0, 140.0)
    assert all(np.isnan(s[c]) for c in STREAK_COLS)


# ---- review of PR 85 (14 Dec 2026): shared mesh, coverage, coarse grid, flat field, runner columns ----

def _textured(clat, clon, lat, lon):
    """A storm with 12 deg spiral bands and tight 30 km spiral streaks, in the storm's own mirrored frame.
    Returns u, v and the east and north distances from the centre (km)."""
    sgn = 1.0 if clat >= 0 else -1.0
    x = ((lon - clon + 180.0) % 360.0 - 180.0) * 111.2 * math.cos(math.radians(clat))
    y = (lat - clat) * 111.2 * sgn
    r = np.maximum(np.hypot(x, y), 1.0)
    th = np.arctan2(y, x)
    vt = np.where(r < 50, 40 * r / 50, 40 * (50 / r) ** 0.6)
    vt = vt * np.where(r > 80, 1 + 0.2 * np.cos(3 * (th + np.log(r / 100) / math.tan(math.radians(12.0)))), 1.0)
    vt = vt + 1.5 * np.cos(2 * math.pi / 30 * (r + 0.18 * r * th))
    return -vt * np.sin(th), vt * np.cos(th) * sgn, x, y * sgn


@pytest.mark.parametrize("clat,clon,fg", [(22.0, 140.0, (23.6, 138.3)), (-17.0, 60.0, (-18.4, 61.9)),
                                          (33.0, -179.6, (34.1, 178.9))])
def test_shared_mesh_gives_the_numbers_of_a_mesh_at_the_centre(clat, clon, fg):
    """The runner builds one mesh per file and storm around the first guess; a member centre 200 km away
    (other hemisphere, across the date line) must score as with its own mesh."""
    from eval.evaluators.tc_structure.streaks import PointMesh
    pieces = [o1280_points_in_box(clat - 11, clat + 11, clon - 13, clon + 13)]
    if clon - 13 < -180:
        pieces = [o1280_points_in_box(clat - 11, clat + 11, clon - 13 + 360, 180.0),
                  o1280_points_in_box(clat - 11, clat + 11, -180.0, clon + 13)]
    lat, lon = (np.concatenate([p[i] for p in pieces]) for i in (0, 1))
    u, v, _, _ = _textured(clat, clon, lat, lon)
    own = streak_scores(lat, lon, u, v, clat, clon)
    shared = streak_scores(lat, lon, u, v, clat, clon, mesh=PointMesh(lat, lon, fg[0], fg[1], 250.0 + 625.0))
    assert all(np.isfinite(own[c]) for c in STREAK_COLS)
    assert 9.0 < own["band_spiral_deg"] < 15.0 and own["streak_arc"] > 0.6          # 12 deg bands
    for c in STREAK_COLS:
        assert shared[c] == pytest.approx(own[c], abs=1e-9), c


def test_mesh_that_does_not_reach_the_local_grid_gives_nan():
    from eval.evaluators.tc_structure.streaks import PointMesh
    lat, lon = o1280_points_in_box(11.0, 33.0, 127.0, 153.0)
    u, v, _, _ = _textured(22.0, 140.0, lat, lon)
    short = PointMesh(lat, lon, 23.5, 140.0, 550.0)       # 167 km north of the centre, reach of one local grid only
    s = streak_scores(lat, lon, u, v, 22.0, 140.0, mesh=short)
    assert all(np.isnan(s[c]) for c in STREAK_COLS)


def test_partial_annulus_is_not_scored():
    """A storm near the edge of a regional file: data on less than 98 % of the 60-400 km annulus gives NaN."""
    lat, lon = o1280_points_in_box(14.0, 30.0, 131.0, 149.0)
    u, v, x, _ = _textured(22.0, 140.0, lat, lon)
    full = streak_scores(lat, lon, u, v, 22.0, 140.0)
    nearly = streak_scores(lat, lon, np.where(x <= 380, u, np.nan), np.where(x <= 380, v, np.nan), 22.0, 140.0)
    for c in STREAK_COLS[:6]:                                         # 99 % of the annulus
        assert nearly[c] == pytest.approx(full[c], rel=0.02, abs=0.05), c
    assert np.isnan(nearly["an6_16_out"])                             # the outer rings are cut: no mean over the rest
    for cut in (300, 0):                                              # 92 % and 50 %
        part = streak_scores(lat, lon, np.where(x <= cut, u, np.nan), np.where(x <= cut, v, np.nan), 22.0, 140.0)
        assert all(np.isnan(part[c]) for c in STREAK_COLS), cut


def test_hole_costs_the_ring_score_only():
    lat, lon = o1280_points_in_box(14.0, 30.0, 131.0, 149.0)
    u, v, x, y = _textured(22.0, 140.0, lat, lon)
    hole = np.hypot(x - 250.0, y) < 30.0                              # 0.6 % of the annulus
    full = streak_scores(lat, lon, u, v, 22.0, 140.0)
    holed = streak_scores(lat, lon, np.where(hole, np.nan, u), np.where(hole, np.nan, v), 22.0, 140.0)
    assert np.isfinite(full["an6_16_out"]) and np.isnan(holed["an6_16_out"])
    for c in STREAK_COLS[:6]:
        assert holed[c] == pytest.approx(full[c], rel=0.02, abs=0.05), c


def test_coarse_grid_and_flat_field():
    lat, lon = o1280_points_in_box(14.0, 30.0, 131.0, 149.0, n_lat=320)      # 36 km points: texture not resolved
    u, v, _, _ = _textured(22.0, 140.0, lat, lon)
    s = streak_scores(lat, lon, u, v, 22.0, 140.0)
    assert all(np.isnan(s[c]) for c in STREAK_COLS)
    lat, lon = o1280_points_in_box(14.0, 30.0, 131.0, 149.0)
    flat = streak_scores(lat, lon, np.full(lat.size, 10.0), np.zeros(lat.size), 22.0, 140.0)
    assert flat["band_std_ms"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(flat["band_arc"]) and np.isnan(flat["streak_spiral_deg"])     # no gradient: no orientation


# two storms in one file (Franklin and Idalia boxes), every member of every field at its own centre
_CENTRES = {"franklin": (25.0, -68.0), "idalia": (24.0, -90.0)}
_SHIFTS = {"y_pred": [(0.0, 0.0), (0.9, -0.8), (-0.7, 1.0)], "y": [(0.3, 0.2), (-0.5, -0.6), (0.4, 0.7)],
           "x_interp": [(0.1, -0.1), (0.2, 0.3), (-0.3, 0.1)]}


def _two_storm_file(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    lat, lon = o1280_points_in_box(10.0, 40.0, -100.0, -58.0)
    order = np.lexsort((lon, -lat))
    lat, lon = lat[order], lon[order]
    states = ["10u", "10v", "2t", "msl"]
    nm = 3
    data = {name: np.zeros((1, nm, lat.size, len(states)), dtype=np.float32) for name in _SHIFTS}
    for name, shifts in _SHIFTS.items():
        for k, (dla, dlo) in enumerate(shifts):
            p = np.full(lat.size, 1010.0)
            for clat, clon in _CENTRES.values():
                u, v, x, y = _textured(clat + dla, clon + dlo, lat, lon)
                data[name][0, k, :, 0] += u
                data[name][0, k, :, 1] += v
                p -= 40.0 * np.exp(-(np.hypot(x, y) / 150.0) ** 2)
            data[name][0, k, :, 2] = 300.0
            data[name][0, k, :, 3] = p * 100.0
    pdir = tmp_path / "preds"
    pdir.mkdir()
    with netCDF4.Dataset(pdir / "predictions_20230826_step024.nc", "w") as d:
        d.createDimension("sample", 1)
        d.createDimension("ensemble_member", nm)
        d.createDimension("grid_point_hres", lat.size)
        d.createDimension("weather_state", len(states))
        d.createVariable("lat_hres", "f4", ("grid_point_hres",))[:] = lat
        d.createVariable("lon_hres", "f4", ("grid_point_hres",))[:] = lon
        ws = d.createVariable("weather_state", str, ("weather_state",))
        for i, s in enumerate(states):
            ws[i] = s
        for name, arr in data.items():
            d.createVariable(name, "f4", ("sample", "ensemble_member", "grid_point_hres", "weather_state"))[:] = arr
    return pdir, lat.astype(np.float32).astype(float), lon.astype(np.float32).astype(float), data, nm


def test_runner_writes_the_columns_for_model_and_truth_not_input(tmp_path):
    """Two storms, shifted members: every model and truth row carries the scores of its own centre (one mesh per
    storm, around the first guess), the input rows are blank, the summary and the metric records follow."""
    import csv
    import json
    from eval.evaluators.tc_structure import run, score

    pdir, lat, lon, data, nm = _two_storm_file(tmp_path)
    out = tmp_path / "out"
    run(pdir, {}, {"events": ["franklin", "idalia"], "n_boot": 50}, output_dir=out, run_label="synthetic")
    rows = list(csv.DictReader(open(out / "cases.csv")))
    assert len(rows) == 2 * 3 * nm and all(r["found"] == "1" for r in rows)
    var = {"model": "y_pred", "truth": "y"}
    for row in rows:
        if row["field"] == "input":
            assert all(row[c] == "" for c in STREAK_COLS)
            continue
        k = int(row["member"])
        c0 = _CENTRES[row["event"]]
        sh = _SHIFTS[var[row["field"]]][k]
        assert abs(float(row["centre_lat"]) - c0[0] - sh[0]) < 0.1 and abs(float(row["centre_lon"]) - c0[1] - sh[1]) < 0.1
        arr = data[var[row["field"]]][0, k].astype(float)
        direct = streak_scores(lat, lon, arr[:, 0], arr[:, 1], float(row["centre_lat"]), float(row["centre_lon"]))
        for c in STREAK_COLS:
            assert float(row[c]) == pytest.approx(direct[c], rel=1e-5, abs=1e-5), (row["event"], row["field"], k, c)
        assert 9.0 < float(row["band_spiral_deg"]) < 15.0                             # 12 deg bands
    summ = json.loads((out / "summary.json").read_text())["events"]
    for ev in _CENTRES:
        vals = [float(r["streak_arc"]) for r in rows if r["event"] == ev and r["field"] == "model"]
        assert summ[ev]["24"]["fields"]["model"]["streak_arc"]["value"] == pytest.approx(np.mean(vals), abs=1e-6)
        assert summ[ev]["24"]["fields"]["input"]["streak_arc"]["value"] is None
    recs = {r["metric"]: r for r in score(out, {}, {})}
    assert recs["tcs_franklin_band_spiral_deg_model_all"]["unit"] == "deg"
    assert recs["tcs_idalia_streak_arc_truth_all"]["unit"] == "fraction"
    assert not any("streak" in m and "_input_" in m for m in recs)


def test_runner_keeps_the_structure_rows_when_the_mesh_fails(tmp_path, monkeypatch):
    """A failing triangulation costs the texture columns of that storm, once, and nothing else."""
    import csv
    from eval.evaluators.tc_structure import run
    from eval.evaluators.tc_structure import runner as tcs_runner

    calls = []

    def broken(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("no triangulation")

    monkeypatch.setattr(tcs_runner, "PointMesh", broken)
    pdir, _, _, _, nm = _two_storm_file(tmp_path)
    out = tmp_path / "out"
    run(pdir, {}, {"events": ["franklin", "idalia"], "n_boot": 50}, output_dir=out, run_label="synthetic")
    rows = list(csv.DictReader(open(out / "cases.csv")))
    assert len(rows) == 2 * 3 * nm and all(r["found"] == "1" and r["rmw_km"] != "" for r in rows)
    assert all(r[c] == "" for r in rows for c in STREAK_COLS)
    assert len(calls) == 2                                            # once per storm, not once per row
