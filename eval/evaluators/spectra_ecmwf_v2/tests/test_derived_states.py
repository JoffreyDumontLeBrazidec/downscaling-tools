"""States tp (clipped at 0) and 10si (sqrt(10u^2 + 10v^2) per member) in both stagers.

Uses a small reduced Gaussian GRIB2 built from the eccodes samples as the template, so the
staged files are real GRIB messages whose shortName the amplitude stage checks.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ec = pytest.importorskip("eccodes")
netCDF4 = pytest.importorskip("netCDF4")

from eval.evaluators.spectra_ecmwf_v2 import _grib_stager, _input_bundle_stager  # noqa: E402
from eval.evaluators.spectra_ecmwf_v2 import _amplitude_computer, runner  # noqa: E402
from eval.evaluators.spectra_ecmwf_v2.core import naming  # noqa: E402

STATES = ["10u", "10v", "2t", "tp"]


def _template(path: Path, short_name: str = "10u") -> tuple[np.ndarray, np.ndarray]:
    gid = ec.codes_grib_new_from_samples("reduced_gg_sfc_grib2")
    try:
        ec.codes_set(gid, "productDefinitionTemplateNumber", 1)
        ec.codes_set_string(gid, "typeOfLevel", "heightAboveGround")
        ec.codes_set(gid, "level", 10)
        ec.codes_set_string(gid, "shortName", short_name)
        lat = np.asarray(ec.codes_get_array(gid, "latitudes"), dtype=np.float64)
        lon = np.asarray(ec.codes_get_array(gid, "longitudes"), dtype=np.float64)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            ec.codes_write(gid, fh)
    finally:
        ec.codes_release(gid)
    return lat, lon


def _fields(n: int, n_m: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    a = rng.normal(size=(1, n_m, n, len(STATES)))
    a[..., STATES.index("tp")] = rng.normal(0.0, 1e-3, size=(1, n_m, n))   # half negative
    return a


def _write_predictions(path: Path, lat, lon, values: np.ndarray) -> None:
    n_m, n = values.shape[1], values.shape[2]
    with netCDF4.Dataset(str(path), "w") as d:
        d.createDimension("sample", 1)
        d.createDimension("ensemble_member", n_m)
        d.createDimension("grid_point_hres", n)
        d.createDimension("grid_point_lres", n)
        d.createDimension("weather_state", len(STATES))
        d.createVariable("lat_hres", "f8", ("grid_point_hres",))[:] = lat
        d.createVariable("lon_hres", "f8", ("grid_point_hres",))[:] = lon
        d.createVariable("lat_lres", "f8", ("grid_point_lres",))[:] = lat
        d.createVariable("lon_lres", "f8", ("grid_point_lres",))[:] = lon
        v = d.createVariable("weather_state", str, ("weather_state",))
        for i, s in enumerate(STATES):
            v[i] = s
        d.createVariable("ensemble_member", "i4", ("ensemble_member",))[:] = np.arange(1, n_m + 1)
        d.createVariable("y_pred", "f8", ("sample", "ensemble_member", "grid_point_hres", "weather_state"))[:] = values
        d.createVariable("x", "f8", ("sample", "ensemble_member", "grid_point_lres", "weather_state"))[:] = values


def _read(path: Path) -> tuple[str, int, np.ndarray]:
    with path.open("rb") as fh:
        gid = ec.codes_grib_new_from_file(fh)
    try:
        return (str(ec.codes_get(gid, "shortName")), int(ec.codes_get(gid, "level")),
                np.asarray(ec.codes_get_values(gid), dtype=np.float64))
    finally:
        ec.codes_release(gid)


def _expected(values: np.ndarray, member_pos: int) -> dict[str, np.ndarray]:
    f = values[0, member_pos]
    return {
        "10si": np.hypot(f[:, STATES.index("10u")], f[:, STATES.index("10v")]),
        "tp": np.maximum(f[:, STATES.index("tp")], 0.0),
    }


def test_state_values_derive_and_clip():
    src = {"10u": np.array([3.0, -1.0]), "10v": np.array([4.0, 0.0]), "tp": np.array([-1e-4, 2e-3])}
    for mod in (_grib_stager, _input_bundle_stager):
        assert np.allclose(mod.state_values(src.__getitem__, "10si"), [5.0, 1.0])
        assert np.allclose(mod.state_values(src.__getitem__, "tp"), [0.0, 2e-3])
        assert np.allclose(mod.state_values(src.__getitem__, "10u"), [3.0, -1.0])


def test_tables_agree():
    for state, d in (("tp", "tp_sfc"), ("10si", "10si_sfc")):
        assert _grib_stager.VARIABLE_CONFIGS[state].dir_name == d
        assert _input_bundle_stager.VARIABLE_MAP[state].dir_name == d
        assert runner._WEATHER_STATE_TO_DIR[state] == d
        assert _amplitude_computer.CONFIGS[state].dir_name == d
        assert d in naming.FIELD_DIRS
    assert _input_bundle_stager.GRIB_PARAM["10si"] == ("10si", 10, "heightAboveGround")
    assert _input_bundle_stager.GRIB_PARAM["tp"][0] == "tp"


def test_prediction_stager_writes_10si_and_clipped_tp(tmp_path):
    tmpl_root = tmp_path / "templates"
    lat, lon = _template(tmpl_root / "10u_sfc" / "1_template_nopoles.grb")
    values = _fields(lat.size, 2)
    pred = tmp_path / "pred"
    pred.mkdir()
    _write_predictions(pred / "predictions_20240912_step024.nc", lat, lon, values)
    out = tmp_path / "grb"
    subprocess.run([sys.executable, str(Path(_grib_stager.__file__)),
                    "--predictions-dir", str(pred), "--out-dir", str(out),
                    "--template-root", str(tmpl_root), "--weather-states", "tp,10si",
                    "--step-list", "24"], check=True)
    for pos, member in enumerate((1, 2)):
        exp = _expected(values, pos)
        sn, lev, vals = _read(out / "10si_sfc" / f"1_20240912_24_{member}_nopoles.grb")
        assert (sn, lev) == ("10si", 10)
        np.testing.assert_allclose(vals, exp["10si"], rtol=1e-5, atol=1e-6)
        sn, _, vals = _read(out / "tp_sfc" / f"1_20240912_24_{member}_nopoles.grb")
        assert sn == "tp"
        assert vals.min() >= 0.0
        np.testing.assert_allclose(vals, exp["tp"], rtol=1e-5, atol=1e-7)


def test_native_input_stager_writes_10si_and_clipped_tp(tmp_path):
    tmpl = tmp_path / "o-template.grib"
    lat, lon = _template(tmpl, short_name="2t")
    values = _fields(lat.size, 2)
    pred = tmp_path / "pred"
    pred.mkdir()
    _write_predictions(pred / "predictions_20240912_step024.nc", lat, lon, values)
    out = tmp_path / "grb_in"
    _input_bundle_stager.stage_native_predictions(pred, out, tmpl, ["tp", "10si"])
    for pos, member in enumerate((1, 2)):
        exp = _expected(values, pos)
        sn, lev, vals = _read(out / "10si_sfc" / f"1_20240912_24_{member}_nopoles.grb")
        assert (sn, lev) == ("10si", 10)
        np.testing.assert_allclose(vals, exp["10si"], rtol=1e-5, atol=1e-6)
        sn, _, vals = _read(out / "tp_sfc" / f"1_20240912_24_{member}_nopoles.grb")
        assert sn == "tp"
        assert vals.min() >= 0.0
        np.testing.assert_allclose(vals, exp["tp"], rtol=1e-5, atol=1e-7)


def test_missing_source_state_is_refused(tmp_path):
    tmpl = tmp_path / "o-template.grib"
    lat, lon = _template(tmpl)
    values = _fields(lat.size, 1)
    pred = tmp_path / "pred"
    pred.mkdir()
    _write_predictions(pred / "predictions_20240912_step024.nc", lat, lon, values)
    with pytest.raises(ValueError, match="no"):
        _input_bundle_stager.stage_native_predictions(pred, tmp_path / "o", tmpl, ["sp"])
