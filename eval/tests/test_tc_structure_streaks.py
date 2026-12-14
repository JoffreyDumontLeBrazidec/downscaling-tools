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
    """A storm with 12 deg spiral bands and tight 30 km spiral streaks, in the storm's own mirrored frame."""
    sgn = 1.0 if clat >= 0 else -1.0
    x = ((lon - clon + 180.0) % 360.0 - 180.0) * 111.2 * math.cos(math.radians(clat))
    y = (lat - clat) * 111.2 * sgn
    r = np.maximum(np.hypot(x, y), 1.0)
    th = np.arctan2(y, x)
    vt = np.where(r < 50, 40 * r / 50, 40 * (50 / r) ** 0.6)
    vt = vt * np.where(r > 80, 1 + 0.2 * np.cos(3 * (th + np.log(r / 100) / math.tan(math.radians(12.0)))), 1.0)
    vt = vt + 1.5 * np.cos(2 * math.pi / 30 * (r + 0.18 * r * th))
    return -vt * np.sin(th), vt * np.cos(th) * sgn, x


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
    u, v, _ = _textured(clat, clon, lat, lon)
    own = streak_scores(lat, lon, u, v, clat, clon)
    shared = streak_scores(lat, lon, u, v, clat, clon, mesh=PointMesh(lat, lon, fg[0], fg[1], 250.0 + 625.0))
    assert all(np.isfinite(own[c]) for c in STREAK_COLS)
    assert 9.0 < own["band_spiral_deg"] < 15.0 and own["streak_arc"] > 0.6          # 12 deg bands
    for c in STREAK_COLS:
        assert shared[c] == pytest.approx(own[c], abs=2e-3), c


def test_partial_annulus_is_not_scored():
    """A storm near the edge of a regional file: data on less than 90 % of the 60-400 km annulus gives NaN."""
    lat, lon = o1280_points_in_box(14.0, 30.0, 131.0, 149.0)
    u, v, x = _textured(22.0, 140.0, lat, lon)
    nearly = streak_scores(lat, lon, np.where(x <= 300, u, np.nan), np.where(x <= 300, v, np.nan), 22.0, 140.0)
    assert all(np.isfinite(nearly[c]) for c in STREAK_COLS)          # 95 % of the annulus
    half = streak_scores(lat, lon, np.where(x <= 0, u, np.nan), np.where(x <= 0, v, np.nan), 22.0, 140.0)
    assert all(np.isnan(half[c]) for c in STREAK_COLS)


def test_hole_drops_its_rings_and_nothing_else():
    lat, lon = o1280_points_in_box(14.0, 30.0, 131.0, 149.0)
    u, v, x = _textured(22.0, 140.0, lat, lon)
    y = (lat - 22.0) * 111.2
    hole = np.hypot(x - 250.0, y) < 30.0
    full = streak_scores(lat, lon, u, v, 22.0, 140.0)
    holed = streak_scores(lat, lon, np.where(hole, np.nan, u), np.where(hole, np.nan, v), 22.0, 140.0)
    assert all(np.isfinite(holed[c]) for c in STREAK_COLS)
    assert holed["an6_16_out"] == pytest.approx(full["an6_16_out"], rel=0.02)
    assert holed["streak_arc"] == pytest.approx(full["streak_arc"], abs=0.005)


def test_coarse_grid_and_flat_field():
    lat, lon = o1280_points_in_box(14.0, 30.0, 131.0, 149.0, n_lat=320)      # 36 km points: texture not resolved
    u, v, _ = _textured(22.0, 140.0, lat, lon)
    s = streak_scores(lat, lon, u, v, 22.0, 140.0)
    assert all(np.isnan(s[c]) for c in STREAK_COLS)
    lat, lon = o1280_points_in_box(14.0, 30.0, 131.0, 149.0)
    flat = streak_scores(lat, lon, np.full(lat.size, 10.0), np.zeros(lat.size), 22.0, 140.0)
    assert flat["band_std_ms"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(flat["band_arc"]) and np.isnan(flat["streak_spiral_deg"])     # no gradient: no orientation


def test_runner_writes_the_columns_for_model_and_truth_not_input(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    import csv
    import json
    from eval.evaluators.tc_structure import run, score

    clat, clon = 25.0, -68.0
    lat, lon = o1280_points_in_box(10.0, 40.0, -100.0, -58.0)
    order = np.lexsort((lon, -lat))
    lat, lon = lat[order], lon[order]
    u, v, x = _textured(clat, clon, lat, lon)
    r = np.hypot(x, (lat - clat) * 111.2)
    p = 1010.0 - 40.0 * np.exp(-(r / 150.0) ** 2)
    states = ["10u", "10v", "2t", "msl"]
    nm = 2
    data = np.zeros((1, nm, lat.size, len(states)), dtype=np.float32)
    data[0, :, :, 0], data[0, :, :, 1], data[0, :, :, 2], data[0, :, :, 3] = u, v, 300.0, p * 100.0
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
        for name in ("y_pred", "y", "x_interp"):
            d.createVariable(name, "f4", ("sample", "ensemble_member", "grid_point_hres", "weather_state"))[:] = data
    out = tmp_path / "out"
    run(pdir, {}, {"events": ["franklin"], "n_boot": 50}, output_dir=out, run_label="synthetic")
    rows = list(csv.DictReader(open(out / "cases.csv")))
    assert len(rows) == 3 * nm and all(r["found"] == "1" for r in rows)
    for row in rows:
        if row["field"] == "input":
            assert all(row[c] == "" for c in STREAK_COLS)
            continue
        direct = streak_scores(lat, lon, data[0, 0, :, 0].astype(float), data[0, 0, :, 1].astype(float),
                               float(row["centre_lat"]), float(row["centre_lon"]))
        for c in STREAK_COLS:
            assert float(row[c]) == pytest.approx(direct[c], abs=2e-3), c
        assert 9.0 < float(row["band_spiral_deg"]) < 15.0                             # 12 deg bands
    summ = json.loads((out / "summary.json").read_text())["events"]["franklin"]["24"]
    assert summ["fields"]["model"]["streak_arc"]["value"] == pytest.approx(float(rows[0]["streak_arc"]), abs=1e-6)
    recs = {r["metric"]: r for r in score(out, {}, {})}
    assert recs["tcs_franklin_band_spiral_deg_model_all"]["unit"] == "deg"
    assert recs["tcs_franklin_streak_arc_truth_all"]["unit"] == "fraction"
