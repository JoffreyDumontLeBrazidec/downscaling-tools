"""precip_read on synthetic files: fair CRPS matches the pair formula, the scores are exact where
the model is the truth, run() writes every file and plot() draws every figure from them alone."""
from __future__ import annotations

import json

import netCDF4 as nc
import numpy as np
import pytest

from eval.evaluators import precip_read
from eval.evaluators.precip_read.core.metrics import fair_crps, pooled, score_sums


def _write(path, *, mode, members=3, seed=0, truth_members=True):
    rng = np.random.default_rng(seed)
    lat1 = np.arange(10.0, 60.0 + 1e-9, 0.5)
    lon1 = np.arange(-30.0, 20.0 + 1e-9, 0.5)
    LA, LO = np.meshgrid(lat1, lon1, indexing="ij")
    n = LA.size
    states = ["2t", "tp"]
    y = rng.gamma(0.3, 0.004, n)
    xi = 0.7 * y + rng.gamma(0.3, 0.001, n)
    with nc.Dataset(str(path), "w") as d:
        d.createDimension("sample", 1)
        d.createDimension("ensemble_member", members)
        d.createDimension("grid_point_hres", n)
        d.createDimension("weather_state", len(states))
        d.createVariable("lat_hres", "f8", ("grid_point_hres",))[:] = LA.ravel()
        d.createVariable("lon_hres", "f8", ("grid_point_hres",))[:] = np.mod(LO.ravel(), 360.0)
        ws = d.createVariable("weather_state", str, ("weather_state",))
        for i, s in enumerate(states):
            ws[i] = s
        full = ("sample", "ensemble_member", "grid_point_hres", "weather_state")
        d.createVariable("y_pred", "f4", full)
        d.createVariable("y", "f4", full if truth_members else ("sample", "grid_point_hres", "weather_state"))
        d.createVariable("x_interp", "f4", full if truth_members else ("sample", "grid_point_hres", "weather_state"))
        for k in range(members):
            yp = {"truth": y, "noise": y * rng.lognormal(0, 0.5, n)}[mode]
            d["y_pred"][0, k, :, :] = np.c_[np.zeros(n), yp]
        if truth_members:
            for k in range(members):
                d["y"][0, k, :, :] = np.c_[np.zeros(n), y]
                d["x_interp"][0, k, :, :] = np.c_[np.zeros(n), xi]
        else:
            d["y"][0, :, :] = np.c_[np.zeros(n), y]
            d["x_interp"][0, :, :] = np.c_[np.zeros(n), xi]


def test_fair_crps_matches_pair_formula():
    rng = np.random.default_rng(1)
    e, o = rng.random((7, 11)), rng.random(11)
    brute = np.abs(e - o).mean(0) - np.abs(e[:, None] - e[None]).sum((0, 1)) / (2 * 7 * 6)
    np.testing.assert_allclose(fair_crps(e, o), brute)


def test_scores_exact_when_model_is_truth():
    rng = np.random.default_rng(2)
    t = rng.gamma(0.5, 3.0, 500)
    s = score_sums(np.stack([t, t, t]), 0.5 * t, t, (1.0,))
    p = pooled([{**s, "lead": 24, "date": "x", "region": "all"}])
    assert p["bias_model"] == pytest.approx(0, abs=1e-12)
    assert p["nrmse_model"] == pytest.approx(0, abs=1e-12)
    assert p["corr_model"] == pytest.approx(1)
    assert p["crps_model"] == pytest.approx(0, abs=1e-12)
    assert p["corr_input"] == pytest.approx(1)
    assert p["bias_input"] < 0


@pytest.mark.parametrize("truth_members", [True, False])
def test_run_then_plot(tmp_path, truth_members):
    pred = tmp_path / "pred"
    pred.mkdir()
    for i, date in enumerate(["20230101", "20230111", "20230122"]):
        for step in (24, 48):
            _write(pred / f"predictions_{date}_step{step:03d}.nc", mode="noise", seed=10 * i + step,
                   truth_members=truth_members)
    import pandas as pd
    rng = np.random.default_rng(5)
    obs_rows = []
    for date in ["20230101", "20230111", "20230122"]:
        for step in (24, 48):
            valid = (pd.Timestamp(date) + pd.Timedelta(hours=step)).strftime("%Y%m%d%H")
            for k in range(60):
                obs_rows.append({"valid": valid, "lat": rng.uniform(36, 59), "lon": rng.uniform(-11, 19), "stnid": k,
                                 "elevation": 0.0, "obs": rng.gamma(0.5, 2.0)})
    obs_rows.append({"valid": "2023010200", "lat": 45.0, "lon": 5.0, "stnid": 999, "elevation": 0.0, "obs": 903.0})
    pd.DataFrame(obs_rows).to_csv(tmp_path / "obs.csv", index=False)
    # box_edge_deg 0: the station counts below are for the whole toy box (the strip has its own test)
    cfg = {"accum_hours": 12, "bootstrap": 50, "run_label": "test", "box_edge_deg": 0,
           "obs": {"csv": str(tmp_path / "obs.csv"), "min_stations": 20, "max_km": 100.0},
           "cases": [{"name": "c1", "label": "Case 1", "date": "20230111", "step": 24, "box": [40, 50, 0, 15]}],
           "map_groups": {"demo": ["c1"]}}
    out = precip_read.run(pred, {}, cfg, output_dir=tmp_path / "out")
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["steps"] == [24, 48] and meta["members"] == [3] and not meta["cases_missing"]
    z = np.load(out / "hist_step024.npz")
    assert z["model"].shape[:2] == (3, 3) and z["truth"].shape[0] == 3
    # every point of every field lands in exactly one bin
    assert (z["truth"].sum(-1)[:, 0] == z["npts"][0]).all()
    precip_read.plot(out, {}, cfg)
    st = pd.read_csv(out / "station_scores_per_date.csv")
    assert set(st.forecast) == {"model", "input", "truth"} and set(st.lead) == {24, 48}
    assert (st[st.region == "all"].n == 60).all()  # the 903 mm report is dropped (limit 900, as quaver)
    for name in ("tp_station_scores.png", "tp_pdf_step024.png", "tp_pdf_step048.png", "tp_scores_by_lead.png", "tp_heavy_area_by_lead.png",
                 "tp_maps_demo.png"):
        assert (out / name).exists(), name


def test_input_from_the_native_grid(tmp_path):
    """Rule 41: with a native x the input row (scores, histograms, cases) is x at the nearest native point."""
    import json

    from eval.evaluators.precip_read.runner import read_tp, run

    pred = tmp_path / "pred"
    pred.mkdir()
    path = pred / "predictions_20230101_step024.nc"
    _write(path, mode="truth")
    with nc.Dataset(str(path), "a") as d:
        la = np.asarray(d["lat_hres"][:])
        lo = np.asarray(d["lon_hres"][:])
        sel = np.arange(0, la.size, 7)
        d.createDimension("grid_point_lres", sel.size)
        d.createVariable("lat_lres", "f8", ("grid_point_lres",))[:] = la[sel]
        d.createVariable("lon_lres", "f8", ("grid_point_lres",))[:] = lo[sel]
        x = d.createVariable("x", "f4", ("sample", "ensemble_member", "grid_point_lres", "weather_state"))
        x[:] = 0.0
        x[0, :, :, 1] = 0.004   # 4 mm on every native point
    info = {}
    _, _, _, xi, _ = read_tp(path, info=info)
    assert info["input_source"] == "x (native input grid)" and np.allclose(xi, 4.0)
    _, _, _, xi_old, _ = read_tp(path, native_input=False, info=info)
    assert "interpolated" in info["input_source"] and not np.allclose(xi_old, 4.0)
    out = run(pred, {}, {}, output_dir=tmp_path / "out")
    assert json.loads((out / "run_meta.json").read_text())["input_source"] == ["x (native input grid)"]


def test_input_member_is_the_control_when_the_file_says_so(tmp_path):
    """The input row is one member: the control when the file names it, else member 0, stated in run_meta."""
    from eval.evaluators.precip_read.runner import read_tp, run

    pred = tmp_path / "pred"
    pred.mkdir()
    path = pred / "predictions_20230101_step024.nc"
    _write(path, mode="truth")
    with nc.Dataset(str(path), "a") as d:
        la, lo = np.asarray(d["lat_hres"][:]), np.asarray(d["lon_hres"][:])
        d.createDimension("grid_point_lres", la.size)
        d.createVariable("lat_lres", "f8", ("grid_point_lres",))[:] = la
        d.createVariable("lon_lres", "f8", ("grid_point_lres",))[:] = lo
        x = d.createVariable("x", "f4", ("sample", "ensemble_member", "grid_point_lres", "weather_state"))
        x[:] = 0.0
        for k in range(3):
            x[0, k, :, 1] = 0.001 * (k + 1)   # member k: (k + 1) mm everywhere
    info = {}
    _, _, _, xi, _ = read_tp(path, info=info)
    assert np.allclose(xi, 1.0) and "not the control" in info["input_member"]
    out = run(pred, {}, {}, output_dir=tmp_path / "o")
    assert "not the control" in json.loads((out / "run_meta.json").read_text())["input_member"][0]
    with nc.Dataset(str(path), "a") as d:
        d.control_member = 2
    _, _, _, xi, _ = read_tp(path, info=info)
    assert np.allclose(xi, 3.0) and "the control (file attribute control_member)" in info["input_member"]
