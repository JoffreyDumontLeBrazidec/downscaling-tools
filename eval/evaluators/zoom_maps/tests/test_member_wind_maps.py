"""Tests for plot_member_wind_maps pure helpers (no rendering)."""
from __future__ import annotations

import numpy as np
import pytest

from eval.evaluators.zoom_maps.core.plot_member_wind_maps import (
    MIN_SPAN_DEG,
    VARIABLES,
    _field,
    _parse_kv,
    box_text,
    build_arg_parser,
    highpass_at_points,
    nearest_grid,
    resolve_extent,
    resolve_scale,
    widen_extent,
)


def test_parse_kv_order_and_values():
    parsed = _parse_kv(["guided=/a/b", "control=/c/d"], "run")
    assert list(parsed.items()) == [("guided", "/a/b"), ("control", "/c/d")]


def test_parse_kv_rejects_bad_spec():
    with pytest.raises(SystemExit):
        _parse_kv(["nodelimiter"], "run")


def test_build_arg_parser_defaults():
    args = build_arg_parser().parse_args(
        ["--date", "20250926", "--step", "24", "--member", "2", "--output-dir", "/tmp/x"]
    )
    assert args.extent == [-45.0, 55.0, 27.0, 72.0]
    # The projection centre defaults to the centre of the box drawn.
    assert args.proj_lon is None and args.proj_lat is None
    extent, _ = resolve_extent(args)
    assert extent == (-45.0, 55.0, 27.0, 72.0)
    assert (args.proj_lon, args.proj_lat) == (5.0, 49.5)
    assert args.region_tag == "europe-cutout"
    # The default variable and its resolved colour scale must stay exactly what
    # the tool did before --variable existed.
    assert args.variable == "wind10m"
    spec, vmin, vmax = resolve_scale(args)
    assert (spec["token"], vmin, vmax) == ("10mwind", 0.0, 25.0)


def test_msl_variable_resolves_its_own_scale_and_token():
    args = build_arg_parser().parse_args(
        ["--date", "20250926", "--step", "24", "--member", "2", "--output-dir", "/tmp/x",
         "--variable", "msl"]
    )
    spec, vmin, vmax = resolve_scale(args)
    assert (spec["token"], vmin, vmax) == ("msl", 960.0, 1040.0)
    assert spec["states"] == ("msl",)


def test_explicit_scale_overrides_the_variable_default():
    args = build_arg_parser().parse_args(
        ["--date", "20250926", "--step", "24", "--member", "2", "--output-dir", "/tmp/x",
         "--variable", "msl", "--vmin", "980", "--vmax", "1020"]
    )
    _, vmin, vmax = resolve_scale(args)
    assert (vmin, vmax) == (980.0, 1020.0)


def test_field_rejects_a_missing_weather_state():
    spec = VARIABLES["msl"]
    arr = np.zeros((4, 2))
    with pytest.raises(SystemExit):
        _field(arr, ["10u", "10v"], spec)


def test_field_converts_pressure_to_hectopascals():
    arr = np.array([[1.0, 2.0, 3.0, 101325.0]])
    val = _field(arr, ["10u", "10v", "2t", "msl"], VARIABLES["msl"])
    assert val[0] == pytest.approx(1013.25)


def test_2t_variable_resolves_its_own_scale_and_token():
    args = build_arg_parser().parse_args(
        ["--date", "20250926", "--step", "24", "--member", "2", "--output-dir", "/tmp/x",
         "--variable", "2t"]
    )
    spec, vmin, vmax = resolve_scale(args)
    # Temperatures are shown in K (house rule), symmetric about 273.15 K so vik's white is 0 degC.
    assert (spec["token"], vmin, vmax) == ("2t", 243.15, 303.15)
    assert spec["cmap"] == "cmc.vik"
    assert spec["states"] == ("2t",)


def test_field_keeps_temperature_in_kelvin():
    arr = np.array([[0.0, 0.0, 273.15, 0.0]])
    val = _field(arr, ["10u", "10v", "2t", "msl"], VARIABLES["2t"])
    assert val[0] == pytest.approx(273.15)


def test_every_variable_declares_a_complete_spec():
    keys = {"states", "combine", "token", "scale", "offset", "cmap",
            "vmin", "vmax", "extend", "subtitle", "cbar_label", "fine_vmax", "house_key"}
    for name, spec in VARIABLES.items():
        assert set(spec) == keys, name
        assert spec["combine"] in ("hypot", "single"), name
        assert spec["vmin"] < spec["vmax"], name


def test_names_units_and_colour_maps_come_from_the_house_table():
    from eval.plotting import variable_spec

    assert VARIABLES["msl"]["cbar_label"] == "Mean sea level pressure (hPa)"
    assert VARIABLES["z_500"]["cbar_label"] == "500 hPa geopotential height (dam)"
    assert VARIABLES["2t"]["cbar_label"] == "2 m temperature (K)"
    for name, spec in VARIABLES.items():
        assert spec["cmap"] == variable_spec(spec["house_key"]).cmap, name
        assert spec["cmap"] not in ("RdBu_r", "RdYlBu_r", "jet", "rainbow"), name


def test_z500_conversion_matches_the_house_table():
    arr = np.array([[5500.0 * 9.80665]])
    val = _field(arr, ["z_500"], VARIABLES["z_500"])
    assert val[0] == pytest.approx(550.0)


def test_field_wind_speed_matches_the_hypotenuse():
    arr = np.array([[3.0, 4.0, 0.0, 0.0]])
    val = _field(arr, ["10u", "10v", "2t", "msl"], VARIABLES["wind10m"])
    assert val[0] == pytest.approx(5.0)


def test_nearest_grid_fills_every_cell_with_nearest_value():
    # Two point clusters with distinct values; every grid cell must carry the
    # value of its nearest cluster — no gaps, no averaging.
    extent = (0.0, 10.0, 0.0, 10.0)
    lat = np.array([2.0, 2.0, 8.0, 8.0])
    lon = np.array([2.0, 2.5, 8.0, 8.5])
    val = np.array([1.0, 1.0, 5.0, 5.0])
    gx, gy, grid = nearest_grid(lat, lon, val, extent=extent, margin=1.0, res=1.0)
    assert grid.shape == (len(gy), len(gx))
    assert not np.isnan(grid).any()
    assert set(np.unique(grid)) == {1.0, 5.0}
    # Cell nearest the (2,2) cluster gets 1.0; nearest the (8,8) cluster gets 5.0.
    assert grid[np.searchsorted(gy, 2.0), np.searchsorted(gx, 2.0)] == 1.0
    assert grid[np.searchsorted(gy, 8.0), np.searchsorted(gx, 8.0)] == 5.0


def test_nearest_grid_raises_outside_extent():
    with pytest.raises(ValueError):
        nearest_grid(
            np.array([50.0]), np.array([120.0]), np.array([1.0]),
            extent=(0.0, 10.0, 0.0, 10.0), margin=1.0, res=1.0,
        )


def test_widen_extent_draws_the_box_as_requested_by_default():
    # owner, 23 Nov 2026: no minimum map size unless --min-span asks for one
    assert MIN_SPAN_DEG == 0.0
    for box in [(-70.0, -45.0, 10.0, 25.0), (4.0, 16.0, 43.0, 49.0), (10.0, 12.0, 46.0, 47.0)]:
        assert widen_extent(box) == box


def test_widen_extent_with_a_min_span_widens_a_small_box_around_its_centre():
    wta = (-70.0, -45.0, 10.0, 25.0)
    assert widen_extent(wta, 12.0) == wta
    lon_min, lon_max, lat_min, lat_max = widen_extent((4.0, 16.0, 43.0, 49.0), 12.0)
    assert (lat_min, lat_max) == (40.0, 52.0)
    assert 0.5 * (lon_min + lon_max) == pytest.approx(10.0, abs=0.01)
    # east-west span measured in degrees of latitude at the centre (46 N)
    assert (lon_max - lon_min) * np.cos(np.radians(46.0)) == pytest.approx(12.0, abs=0.02)
    # a box that crosses the dateline is left alone
    assert widen_extent((170.0, -170.0, 0.0, 5.0), 12.0) == (170.0, -170.0, 0.0, 5.0)


def test_resolve_extent_centres_the_projection_on_the_box_drawn(capsys):
    args = build_arg_parser().parse_args(
        ["--date", "20230828", "--step", "24", "--output-dir", "/tmp/x",
         "--extent", "-76", "-64", "22", "34"]
    )
    extent, line = resolve_extent(args)
    assert extent == (-76.0, -64.0, 22.0, 34.0)   # drawn as requested, no widening
    assert args.proj_lon == pytest.approx(-70.0) and args.proj_lat == pytest.approx(28.0)
    assert line.startswith("map box ") and "widened" not in line
    assert "extent used" in capsys.readouterr().out


def test_resolve_extent_widens_only_when_min_span_is_given():
    args = build_arg_parser().parse_args(
        ["--date", "20230828", "--step", "24", "--output-dir", "/tmp/x",
         "--extent", "-76", "-64", "22", "34", "--min-span", "12"]
    )
    extent, line = resolve_extent(args)
    assert extent[2:] == (22.0, 34.0)
    assert "widened from 76.0–64.0°W, 22.0–34.0°N" in line


def test_box_text_names_hemispheres():
    assert box_text((-76.0, -64.0, 22.0, 34.0)) == "76.0–64.0°W, 22.0–34.0°N"
    assert box_text((-10.0, 25.0, -5.0, 5.0)) == "10.0°W–25.0°E, 5.0°S–5.0°N"


def test_highpass_at_points_keeps_grid_scale_detail_and_removes_the_large_scale():
    # Points on a 0.1 degree lattice: a smooth large-scale ramp plus a
    # checkerboard at the grid scale. The high-pass at the points must return the
    # checkerboard with its full amplitude and no trace of the ramp.
    lon1 = np.arange(0.0, 20.0, 0.1)
    lat1 = np.arange(40.0, 55.0, 0.1)
    lon, lat = (a.ravel() for a in np.meshgrid(lon1, lat1))
    i, j = (a.ravel() for a in np.meshgrid(np.arange(lon1.size), np.arange(lat1.size)))
    checker = np.where((i + j) % 2 == 0, 1.0, -1.0)
    ramp = 0.5 * lon + 0.2 * lat
    fine = highpass_at_points(lat, lon, ramp + checker, extent=(6.0, 14.0, 44.0, 51.0),
                              res=0.1, fine_cut_deg=0.6, margin=3.0)
    inner = (lon > 6) & (lon < 14) & (lat > 44) & (lat < 51)
    assert np.isfinite(fine[inner]).all()
    assert np.corrcoef(fine[inner], checker[inner])[0, 1] > 0.99
    assert np.abs(fine[inner] - checker[inner]).max() < 0.05



def test_grid_names_in_titles():
    """Titles name the grids read from a global file's size (O96 -> O320 lane), not a fixed O1280."""
    from eval.evaluators.zoom_maps.core import plot_member_wind_maps as pm

    assert pm.octahedral_name(40_320) == "O96"
    assert pm.octahedral_name(421_120) == "O320"
    assert pm.octahedral_name(6_599_680) == "O1280"
    assert pm.octahedral_name(123_456) is None            # a regional file (E2 box) keeps the defaults
    titles, hres = pm.panel_titles({"MF4": "MF4 ({hres})"}, 40_320, 421_120)
    assert hres == "O320"
    assert titles["eefo"] == "Input (EEFO O96)" and "ENFO O320" in titles["enfo"]
    assert titles["MF4"] == "MF4 (O320, 36 km)"   # {hres} in a --title carries the km
    assert pm.default_title("EDM30", hres) == "Model, EDM30 (O320)"
    titles, hres = pm.panel_titles({}, 7_000, 300_000)
    assert hres == "O1280" and titles == pm.DEFAULT_TITLES
    assert pm.default_title("model") == "Model (O1280)"


def test_smooth_refine_never_leaves_native_range():
    """Cubic refinement overshoots on thin triangles (page 03 printed 7e13 m/s, 23 Nov 2026); it is clipped."""
    import numpy as np
    from matplotlib.tri import Triangulation

    from eval.evaluators.zoom_maps.core.plot_member_wind_maps import smooth_refine

    rng = np.random.default_rng(0)
    x = np.r_[rng.uniform(0, 1, 200), [0.0, 1.0, 0.5]]
    y = np.r_[rng.uniform(0, 1, 200), [0.0, 0.0, 1e-6]]       # a sliver triangle near y = 0
    v = rng.uniform(0, 30, x.size)
    (_, _, v2), = smooth_refine(Triangulation(x, y), [v])
    assert np.nanmin(v2) >= v.min() - 1e-9 and np.nanmax(v2) <= v.max() + 1e-9


def test_input_source_falls_back_to_x_interp():
    """A file without the native input draws its input panel from x_interp, and says so; with neither, no panel."""
    import numpy as np
    import xarray as xr

    from eval.evaluators.zoom_maps.core.plot_member_wind_maps import input_source

    hres = {"lat_hres": ("grid_point_hres", np.arange(4.0)), "lon_hres": ("grid_point_hres", np.arange(4.0))}
    lres = {"lat_lres": ("grid_point_lres", np.arange(2.0)), "lon_lres": ("grid_point_lres", np.arange(2.0))}
    native = xr.Dataset({**hres, **lres, "x": (("grid_point_lres",), np.zeros(2))})
    interp = xr.Dataset({**hres, "x_interp": (("grid_point_hres",), np.zeros(4))})
    name, lat, _, note = input_source(native)
    assert (name, lat.size, note) == ("x", 2, "")
    name, lat, _, note = input_source(interp)
    assert (name, lat.size) == ("x_interp", 4) and "interpolated" in note
    assert input_source(xr.Dataset(hres)) is None


def test_gouraud_mesh_draws_the_same_pixels_as_tripcolor():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.tri import Triangulation

    from eval.evaluators.zoom_maps.core.plot_member_wind_maps import _gouraud_mesh

    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 10, 3000), rng.uniform(0, 5, 3000)
    tri, v = Triangulation(x, y), np.sin(x) + y
    shots = []
    for ours in (False, True):
        fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
        if ours:
            _gouraud_mesh(ax, tri, v, cmap="viridis", vmin=0.0, vmax=5.0)
        else:
            ax.tripcolor(tri, v, shading="gouraud", cmap="viridis", vmin=0.0, vmax=5.0, rasterized=True)
        fig.canvas.draw()
        shots.append(np.asarray(fig.canvas.buffer_rgba()).copy())
        plt.close(fig)
    assert np.array_equal(*shots)


def test_pick_input_member_by_label_else_by_position():
    import numpy as np
    import xarray as xr

    from eval.evaluators.zoom_maps.core.plot_member_wind_maps import pick_input_member

    plain = xr.DataArray(np.arange(4.0)[:, None] * np.ones((4, 3)), dims=("input_member", "grid_point_hres"))
    assert [float(pick_input_member(plain, m)[0]) for m in (1, 2, 4, 9)] == [0.0, 1.0, 3.0, 0.0]
    labelled = plain.assign_coords(input_member=[0, 1, 2, 3])
    assert [float(pick_input_member(labelled, m)[0]) for m in (0, 3, 7)] == [0.0, 3.0, 0.0]
    other = xr.DataArray(np.ones((2, 3)), dims=("ensemble_member", "grid_point_hres"))
    assert pick_input_member(other, 1) is other
