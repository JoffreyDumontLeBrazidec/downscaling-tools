"""MARS retrieval and predictions_*.nc assembly for PrepML output.

Retrieves PrepML predictions from MARS/FDB using an expver identifier,
loads truth/input from reference GRIBs, and assembles them into the
same predictions_YYYYMMDD_stepNNN.nc format as manual inference.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

LOG = logging.getLogger(__name__)

_SURFACE_PARAMS = {
    "10u", "10v", "2d", "2t", "cp", "hcc", "lcc", "mcc",
    "msl", "skt", "sp", "ssrd", "strd", "tcc", "tcw", "tp",
}

# The "core" pressure-level outputs that the surface-plus-core-pl mode
# keeps alongside all surface params. Matches manual_inference's
# dataset.resolve_output_weather_states("surface-plus-core-pl").
_CORE_PL_STATES = ("t_850", "z_500")

_PL_RE = re.compile(r"^([a-z]+)_(\d+)$")


def weather_state_to_mars(state: str) -> dict[str, Any]:
    """Map a weather state name to MARS request parameters.

    Surface states (e.g. '2t', '10u') -> {'param': '2t', 'levtype': 'sfc'}
    Pressure-level states (e.g. 'z_500') -> {'param': 'z', 'levtype': 'pl', 'level': 500}
    """
    if state in _SURFACE_PARAMS:
        return {"param": state, "levtype": "sfc"}

    m = _PL_RE.match(state)
    if m:
        return {"param": m.group(1), "levtype": "pl", "level": int(m.group(2))}

    raise ValueError(
        f"Unknown weather state '{state}'. "
        f"Expected a surface param ({sorted(_SURFACE_PARAMS)}) "
        f"or a pressure-level param like 'z_500', 't_850'."
    )


def group_weather_states_for_mars(
    states: list[str],
) -> dict[str, dict[str, list]]:
    """Group weather states into MARS request groups by levtype.

    Returns:
        {"sfc": {"params": [...]}, "pl": {"params": [...], "levels": [...]}}
    """
    groups: dict[str, dict[str, list]] = {
        "sfc": {"params": []},
        "pl": {"params": [], "levels": []},
    }
    seen_pl: set[str] = set()
    for state in states:
        mapped = weather_state_to_mars(state)
        levtype = mapped["levtype"]
        if levtype == "sfc":
            groups["sfc"]["params"].append(mapped["param"])
        else:
            param = mapped["param"]
            if param not in seen_pl:
                groups["pl"]["params"].append(param)
                seen_pl.add(param)
            level = mapped["level"]
            if level not in groups["pl"]["levels"]:
                groups["pl"]["levels"].append(level)
    return groups


def build_prediction_request(
    *,
    expver: str,
    date: str,
    step: int,
    members: list[int],
    output_mars: dict[str, str],
    weather_states: list[str],
) -> list[dict[str, Any]]:
    """Build MARS RETRIEVE request(s) for PrepML predictions.

    Returns a list of request dicts (one per levtype present in weather_states).
    """
    groups = group_weather_states_for_mars(weather_states)
    number_str = "/".join(str(m) for m in members)

    requests: list[dict[str, Any]] = []

    # Base request fields. Include "domain": "g" to force grid-point output
    # and avoid earthkit's spectral→grid expansion which uses enormous memory.
    base = {
        "class": output_mars["class"],
        "stream": output_mars["stream"],
        "type": output_mars["type"],
        "expver": expver,
        "date": date,
        "time": "0000",
        "step": step,
        "number": number_str,
        "domain": "g",
    }

    if groups["sfc"]["params"]:
        requests.append({
            **base,
            "levtype": "sfc",
            "param": groups["sfc"]["params"],
        })

    if groups["pl"]["params"]:
        requests.append({
            **base,
            "levtype": "pl",
            "param": groups["pl"]["params"],
            "levelist": sorted(groups["pl"]["levels"]),
        })

    return requests


def _deaccumulate_tp_xarray(ds: "xr.Dataset", *, window_hours: int = 6) -> "xr.Dataset":
    """Replace tp(step=N) with tp(N) - tp(N-window_hours) for N > window_hours.

    Step == window_hours is left unchanged. Other variables are untouched.
    Defensive against unsorted step coords.
    """
    if "tp" not in ds.variables or "step" not in ds["tp"].dims:
        return ds
    steps = ds["step"].values
    if str(steps.dtype).startswith("timedelta"):
        steps_h = steps.astype("timedelta64[h]").astype(int)
    else:
        steps_h = np.asarray(steps).astype(int)

    tp = ds["tp"].values
    new = tp.copy()
    step_axis = ds["tp"].dims.index("step")
    for i, end in enumerate(steps_h):
        end_i = int(end)
        if end_i == window_hours:
            continue
        start_i = end_i - window_hours
        prev = np.where(steps_h == start_i)[0]
        if prev.size == 0:
            continue
        prev_idx = int(prev[0])
        sl_cur = [slice(None)] * tp.ndim
        sl_prev = [slice(None)] * tp.ndim
        sl_cur[step_axis] = i
        sl_prev[step_axis] = prev_idx
        new[tuple(sl_cur)] = tp[tuple(sl_cur)] - tp[tuple(sl_prev)]
    return ds.assign(tp=(ds["tp"].dims, new))


def retrieve_predictions_from_mars(
    *,
    expver: str,
    date: str,
    step: int,
    members: list[int],
    output_mars: dict[str, str],
    weather_states: list[str],
) -> "xr.Dataset":
    """Retrieve PrepML predictions from MARS and return as xarray Dataset.

    Requires earthkit.data and MARS access (AC login nodes only).
    """
    import earthkit.data as ekd
    import xarray as xr

    requests = build_prediction_request(
        expver=expver, date=date, step=step, members=members,
        output_mars=output_mars, weather_states=weather_states,
    )
    datasets = []
    for req in requests:
        LOG.info("MARS retrieve: expver=%s date=%s step=%d levtype=%s", expver, date, step, req["levtype"])
        ds = ekd.from_source("mars", req).to_xarray(squeeze=False)
        if "level_type" in ds.dims:
            ds = ds.squeeze(dim="level_type", drop=True)
        datasets.append(ds)

    merged = xr.merge(datasets)
    if os.environ.get("PREPML_TP_DEACCUM", "1") == "1":
        merged = _deaccumulate_tp_xarray(merged, window_hours=6)
    return merged


def _reshape_to_prediction_format(
    ds_pred: "xr.Dataset",
    weather_states: list[str],
) -> "xr.Dataset":
    """Reshape raw MARS xarray dataset to predictions_*.nc format.

    Produces y_pred array with (ensemble_member, weather_state, grid_point_hres) dims.
    """
    import pandas as pd
    import xarray as xr

    if "values" in ds_pred.dims:
        ds_pred = ds_pred.rename({"values": "grid_point_hres"})
    grid_points = range(ds_pred.sizes["grid_point_hres"])
    ds_pred = ds_pred.assign_coords(grid_point_hres=grid_points)

    if "number" in ds_pred.dims:
        ds_pred = ds_pred.rename({"number": "ensemble_member"})

    if "latitude" in ds_pred:
        ds_pred = ds_pred.rename({"latitude": "lat_hres", "longitude": "lon_hres"})
    ds_pred["lon_hres"] = ((ds_pred.lon_hres + 180) % 360) - 180

    state_arrays = []
    for state in weather_states:
        mapped = weather_state_to_mars(state)
        param = mapped["param"]
        if mapped["levtype"] == "pl":
            level = mapped["level"]
            arr = ds_pred[param].sel(level=level).drop_vars("level")
        else:
            arr = ds_pred[param]
        state_arrays.append(arr)

    ds_pred["y_pred"] = xr.concat(
        state_arrays,
        dim=pd.Index(weather_states, name="weather_state"),
    )
    ds_pred.y_pred.attrs["lon"] = "lon_hres"
    ds_pred.y_pred.attrs["lat"] = "lat_hres"

    if "step" in ds_pred.coords:
        ds_pred = ds_pred.assign_coords(
            step=ds_pred.step.values.astype("timedelta64[h]").astype(int)
        )

    for var in ds_pred.variables.values():
        if "_earthkit" in var.attrs:
            del var.attrs["_earthkit"]

    return ds_pred


def discover_weather_states_from_bundle(
    bundle_path: str | Path,
    *,
    mode: str = "surface-plus-core-pl",
) -> list[str]:
    """Enumerate the canonical weather_states that a bundle file can supply.

    Manual inference's bundle-prediction path reads `name_to_idx_out` from the
    model and filters via `resolve_output_weather_states("surface-plus-core-pl")`.
    PrepML doesn't load the model, so the parallel canonical source is the
    bundle's own `target_hres_*` variables — which is what manual ultimately
    compares predictions against. Returning the bundle's available weather_states
    keeps both backends pointing at the same evaluation surface.

    `mode`:
      - "surface-plus-core-pl" (default): all surface params present in the
        bundle plus z_500/t_850 if the bundle's PL stack contains them.
      - "all-surface-only": surface params only (no PL).

    Surface params come from `_SURFACE_PARAMS`. Pressure-level inclusion
    requires the bundle to expose a `target_level` array containing the
    requested level and the base PL variable (e.g. `target_hres_z` for `z_500`).
    """
    bundle_path = Path(bundle_path)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Bundle file does not exist: {bundle_path}")

    import netCDF4 as nc

    with nc.Dataset(str(bundle_path), "r") as ds:
        target_vars = [v for v in ds.variables if v.startswith("target_hres_")]
        sfc_params: list[str] = []
        for v in sorted(target_vars):
            param = v[len("target_hres_"):]
            if param in _SURFACE_PARAMS:
                sfc_params.append(param)

        pl_states: list[str] = []
        if mode == "surface-plus-core-pl":
            target_levels = (
                set(int(x) for x in ds["target_level"][:])
                if "target_level" in ds.variables else set()
            )
            for state in _CORE_PL_STATES:
                m = _PL_RE.match(state)
                if not m:
                    continue
                base, level = m.group(1), int(m.group(2))
                if f"target_hres_{base}" in ds.variables and level in target_levels:
                    pl_states.append(state)

    if mode not in ("surface-plus-core-pl", "all-surface-only"):
        raise ValueError(
            f"Unsupported weather_states discovery mode {mode!r}. "
            f"Expected 'surface-plus-core-pl' or 'all-surface-only'."
        )

    return sfc_params + pl_states


def canonicalize_prepml_predictions(
    *,
    ds_pred: "xr.Dataset",
    ds_bundle: "xr.Dataset | None",
    date: str,
    step: int,
    members: list[int],
    weather_states: list[str],
    checkpoint_id: str,
) -> "xr.Dataset":
    """Project raw-PrepML predictions into the canonical manual NC schema.

    `ds_pred` is the output of `_reshape_to_prediction_format`:
        y_pred dims: (weather_state, ensemble_member, forecast_reference_time, step, grid_point_hres)
    `ds_bundle` is the output of `_load_bundle_truth_and_input`:
        y dims: (weather_state, grid_point_hres)
        x dims: (weather_state, grid_point_lres)
        plus lat_hres/lon_hres/lat_lres/lon_lres coord arrays.

    The returned dataset matches `validate_predictions_dataset()` from
    `eval/predict/dataset_builder.py` exactly:
        y_pred / y / x dims: (sample, ensemble_member, grid_point_*, weather_state)
        + date / init_date / lead_step_hours / valid_time as sample-dim vars
        + lat/lon coord arrays
        + init_date / lead_step_hours / checkpoint_id ds attrs.

    The downstream evaluators read this canonical layout; manual_inference
    already produces it. This function bridges the gap so PrepML output is
    interchangeable for every downstream stage.
    """
    from eval.predict.dataset_builder import build_prediction_dataset

    init_date = np.datetime64(
        f"{date[:4]}-{date[4:6]}-{date[6:]}T00:00:00",
        "ns",
    )

    # y_pred raw shape: (ws, ens, fcst=1, step=1, grid_hres) — transpose to (sample, ens, grid_hres, ws)
    y_pred_raw = ds_pred["y_pred"].values
    if y_pred_raw.ndim != 5:
        raise ValueError(
            f"Expected ds_pred['y_pred'] to be 5D (ws, ens, fcst, step, grid); got shape {y_pred_raw.shape}"
        )
    # (ws, ens, fcst, step, grid) -> (fcst*step, ens, grid, ws)
    n_ws, n_ens, n_fcst, n_step, n_grid_hres = y_pred_raw.shape
    if n_fcst != 1 or n_step != 1:
        raise ValueError(
            f"Canonicalizer assumes one (fcst, step) per file; got fcst={n_fcst} step={n_step}"
        )
    # (ws, ens, 1, 1, grid) -> (sample=1, ens, grid, ws)
    y_pred = np.transpose(y_pred_raw[:, :, 0, 0, :], (1, 2, 0))[None, :, :, :]

    if ds_bundle is not None and "y" in ds_bundle:
        y_bundle = ds_bundle["y"].values
        # Per-member bundle (member, ws, grid_hres) — use directly without broadcast.
        # Single-member bundle (ws, grid_hres) — broadcast the one truth across all members.
        # The per-member shape is the correct one for ENS lanes whose bundles' target_hres_*
        # come from per-member ENS-HRES references (e.g. enfo_o320_..._mem1to10_..._sfc_y.grib).
        if y_bundle.ndim == 3:
            if y_bundle.shape != (n_ens, n_ws, n_grid_hres):
                raise ValueError(
                    f"Per-member bundle y shape {y_bundle.shape} does not match predictions "
                    f"({n_ens}, {n_ws}, {n_grid_hres})"
                )
            # (member, ws, grid) -> (sample=1, member, grid, ws)
            y = np.transpose(y_bundle, (0, 2, 1))[None, :, :, :]
        elif y_bundle.shape == (n_ws, n_grid_hres):
            y_single = y_bundle.T  # (grid_hres, ws)
            y = np.broadcast_to(y_single[None, None, :, :], (1, n_ens, n_grid_hres, n_ws)).copy()
        else:
            raise ValueError(
                f"Bundle y shape {y_bundle.shape} does not match predictions: "
                f"expected ({n_ws}, {n_grid_hres}) for shared truth or "
                f"({n_ens}, {n_ws}, {n_grid_hres}) for per-member truth"
            )
    else:
        y = np.full((1, n_ens, n_grid_hres, n_ws), np.nan, dtype=y_pred.dtype)

    if ds_bundle is not None and "x" in ds_bundle:
        x_bundle = ds_bundle["x"].values
        # Same per-member vs single-member dispatch as for y.
        if x_bundle.ndim == 3:
            if x_bundle.shape[0] != n_ens or x_bundle.shape[1] != n_ws:
                raise ValueError(
                    f"Per-member bundle x shape {x_bundle.shape} does not match expected "
                    f"({n_ens}, {n_ws}, n_grid_lres)"
                )
            n_grid_lres = x_bundle.shape[2]
            # (member, ws, grid) -> (sample=1, member, grid, ws)
            x = np.transpose(x_bundle, (0, 2, 1))[None, :, :, :]
        else:
            n_grid_lres = x_bundle.shape[1]
            x_single = x_bundle.T  # (grid_lres, ws)
            x = np.broadcast_to(x_single[None, None, :, :], (1, n_ens, n_grid_lres, n_ws)).copy()
    else:
        x = np.zeros((1, n_ens, 0, n_ws), dtype=y_pred.dtype)
        n_grid_lres = 0

    def _coord(name: str) -> np.ndarray | None:
        for source in (ds_bundle, ds_pred):
            if source is not None and name in source:
                return np.asarray(source[name].values)
        return None

    lon_hres = _coord("lon_hres")
    lat_hres = _coord("lat_hres")
    lon_lres = _coord("lon_lres")
    lat_lres = _coord("lat_lres")

    if lon_hres is None or lat_hres is None:
        raise ValueError("Cannot canonicalize: lon_hres/lat_hres missing from both ds_pred and ds_bundle")

    # build_prediction_dataset requires lon_lres/lat_lres arrays whose length
    # matches x's grid_point_lres dim. If the bundle didn't provide real coord
    # arrays, fall back to placeholder arrays of the right length so dataset
    # construction succeeds; we drop them after build so the canonical schema
    # validator surfaces the missing-coord error rather than silently lying.
    lon_lres_arr = np.arange(n_grid_lres, dtype="float32") if lon_lres is None else lon_lres
    lat_lres_arr = np.arange(n_grid_lres, dtype="float32") if lat_lres is None else lat_lres

    ds_canonical = build_prediction_dataset(
        x=x,
        y=y,
        y_pred=y_pred,
        lon_lres=lon_lres_arr,
        lat_lres=lat_lres_arr,
        lon_hres=lon_hres,
        lat_hres=lat_hres,
        weather_states=list(weather_states),
        init_date=init_date,
        lead_step_hours=int(step),
        member_ids=list(members),
        include_member_views=False,
    )
    ds_canonical.attrs["checkpoint_id"] = str(checkpoint_id)

    # Drop the lat_lres/lon_lres coords if the bundle did not provide them —
    # leaving zero-length arrays would mislead downstream consumers.
    if lon_lres is None and "lon_lres" in ds_canonical:
        ds_canonical = ds_canonical.drop_vars("lon_lres")
    if lat_lres is None and "lat_lres" in ds_canonical:
        ds_canonical = ds_canonical.drop_vars("lat_lres")

    return ds_canonical


def assemble_predictions_file(
    *,
    expver: str,
    date: str,
    step: int,
    members: list[int],
    output_mars: dict[str, str],
    weather_states: list[str],
    bundle_dir: str | Path,
    bundle_filename_tpl: str,
    output_dir: Path,
    checkpoint_id: str | None = None,
) -> Path:
    """Retrieve predictions from MARS, load truth+input from bundles, write predictions_*.nc.

    Output matches the canonical manual_inference schema enforced by
    `eval.predict.dataset_builder.validate_predictions_dataset`. Downstream
    evaluators read this layout uniformly regardless of backend.

    Args:
        bundle_dir: directory containing input bundle .nc files (predict.input_root)
        bundle_filename_tpl: bundle filename template with {date}, {member:02d}, {step:03d} placeholders
        checkpoint_id: identifier written to ds.attrs['checkpoint_id'] (defaults to expver)

    Returns path to written file.
    """
    import xarray as xr

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"predictions_{date}_step{int(step):03d}.nc"

    # 1. Retrieve predictions from MARS and extract y_pred
    LOG.info("Retrieving predictions for date=%s step=%d", date, step)
    ds_raw = retrieve_predictions_from_mars(
        expver=expver, date=date, step=step, members=members,
        output_mars=output_mars, weather_states=weather_states,
    )
    ds_pred = _reshape_to_prediction_format(ds_raw, weather_states)
    # Extract only what we need, then free the raw MARS data
    y_pred_ds = ds_pred[["y_pred", "lon_hres", "lat_hres"]].load()
    del ds_raw, ds_pred

    # 2. Load per-member truth (y) and input (x) from bundles. Each bundle's
    # target_hres_* / in_lres_* is per-member (sourced from enfo_o320_..._mem1to10_..._
    # ref grib), so the loader stacks across members rather than broadcasting member=1.
    bundle_dir = Path(bundle_dir)
    ds_bundle = _load_bundle_truth_and_input_per_member(
        bundle_dir, bundle_filename_tpl, date, step, weather_states, members,
    )

    # 3. Project into canonical (manual_inference) schema
    ds_out = canonicalize_prepml_predictions(
        ds_pred=y_pred_ds,
        ds_bundle=ds_bundle,
        date=date,
        step=int(step),
        members=members,
        weather_states=list(weather_states),
        checkpoint_id=checkpoint_id or expver,
    )

    # 4. Write
    if out_path.exists():
        out_path.unlink()
    ds_out.to_netcdf(out_path, mode="w")
    LOG.info("Wrote %s", out_path)
    return out_path


def _extract_state_from_bundle(
    ds: "xr.Dataset",
    prefix: str,
    state: str,
    grid_dim: str,
    level_dim: str | None = None,
) -> "np.ndarray":
    """Extract a single weather state from bundle variables.

    Maps weather state names to bundle variable names:
      '2t' -> f'{prefix}_2t' (surface, shape: (grid_points,))
      'z_500' -> f'{prefix}_z' at level=500 (PL, shape: (grid_points,))
    """
    mapped = weather_state_to_mars(state)
    param = mapped["param"]
    var_name = f"{prefix}_{param}"

    if var_name not in ds:
        raise KeyError(f"Bundle variable '{var_name}' not found for state '{state}'")

    arr = ds[var_name]
    if mapped["levtype"] == "pl":
        level = mapped["level"]
        if level_dim and level_dim in arr.dims:
            arr = arr.sel({level_dim: level})
        else:
            raise KeyError(
                f"PL variable '{var_name}' has no '{level_dim}' dim for level={level}"
            )

    return arr.values


def _load_bundle_truth_and_input(
    bundle_dir: Path,
    bundle_filename_tpl: str,
    date: str,
    step: int,
    weather_states: list[str],
    member: int = 1,
) -> "xr.Dataset | None":
    """Load truth (y) and input (x) from an input bundle file.

    Uses member 1 by default — truth is the same across ensemble members.
    Returns a dataset with 'y', 'x', coordinate arrays, or None if bundle not found.
    """
    import pandas as pd
    import xarray as xr

    bundle_name = bundle_filename_tpl.format(date=date, member=member, step=step)
    bundle_path = bundle_dir / bundle_name
    if not bundle_path.exists():
        LOG.warning("Bundle not found: %s", bundle_path)
        return None

    LOG.info("Loading truth+input from bundle: %s", bundle_path)
    # Use netCDF4 directly instead of xarray to avoid OOM — xarray's
    # open_dataset loads all metadata/chunks greedily even with drop_variables.
    import netCDF4 as nc

    try:
        ds = nc.Dataset(str(bundle_path), "r")
    except Exception:
        LOG.warning("Failed to open bundle: %s", bundle_path, exc_info=True)
        return None

    try:
        # Build y (truth) from target_hres_* variables
        y_arrays = []
        for state in weather_states:
            mapped = weather_state_to_mars(state)
            param = mapped["param"]
            var_name = f"target_hres_{param}"
            if var_name not in ds.variables:
                LOG.warning("Bundle missing truth variable %s", var_name)
                return None
            arr = ds[var_name][:]
            if mapped["levtype"] == "pl":
                # Select the target level from the target_level dimension
                level = mapped["level"]
                target_levels = ds["target_level"][:] if "target_level" in ds.variables else None
                if target_levels is not None:
                    level_idx = int(np.where(target_levels == level)[0][0])
                    arr = arr[level_idx]
                else:
                    LOG.warning("No target_level dim for PL variable %s", var_name)
                    return None
            y_arrays.append(arr)

        y = np.stack(y_arrays, axis=0)  # (weather_state, grid_point_hres)

        # Build x (input) from in_lres_* variables
        x_arrays = []
        for state in weather_states:
            mapped = weather_state_to_mars(state)
            param = mapped["param"]
            var_name = f"in_lres_{param}"
            if var_name not in ds.variables:
                LOG.debug("Input variable %s not in bundle, skipping x", var_name)
                x_arrays = []
                break
            arr = ds[var_name][:]
            if mapped["levtype"] == "pl":
                level = mapped["level"]
                levels = ds["level"][:] if "level" in ds.variables else None
                if levels is not None:
                    level_idx = int(np.where(levels == level)[0][0])
                    arr = arr[level_idx]
                else:
                    x_arrays = []
                    break
            x_arrays.append(arr)

        # Load coordinate arrays
        coords_data: dict[str, np.ndarray] = {}
        for coord in ("lat_hres", "lon_hres", "lat_lres", "lon_lres"):
            if coord in ds.variables:
                coords_data[coord] = ds[coord][:]

    except Exception:
        LOG.warning("Failed to extract truth/input from bundle: %s", bundle_path, exc_info=True)
        return None
    finally:
        ds.close()

    # Build xarray dataset from numpy arrays
    result_vars: dict[str, Any] = {}

    result_vars["y"] = xr.DataArray(
        y,
        dims=["weather_state", "grid_point_hres"],
        coords={
            "weather_state": pd.Index(weather_states, name="weather_state"),
            "grid_point_hres": np.arange(y.shape[1]),
        },
    )
    result_vars["y"].attrs["lon"] = "lon_hres"
    result_vars["y"].attrs["lat"] = "lat_hres"

    if x_arrays:
        x = np.stack(x_arrays, axis=0)
        result_vars["x"] = xr.DataArray(
            x,
            dims=["weather_state", "grid_point_lres"],
            coords={
                "weather_state": pd.Index(weather_states, name="weather_state"),
                "grid_point_lres": np.arange(x.shape[1]),
            },
        )
        result_vars["x"].attrs["lon"] = "lon_lres"
        result_vars["x"].attrs["lat"] = "lat_lres"

    for coord_name, coord_arr in coords_data.items():
        dim = "grid_point_hres" if "hres" in coord_name else "grid_point_lres"
        result_vars[coord_name] = xr.DataArray(coord_arr, dims=[dim])

    return xr.Dataset(result_vars)


def _load_bundle_truth_and_input_per_member(
    bundle_dir: Path,
    bundle_filename_tpl: str,
    date: str,
    step: int,
    weather_states: list[str],
    members: list[int],
) -> "xr.Dataset | None":
    """Load truth (y) and input (x) per-member, stacked along a leading `member` dim.

    The bundles' `target_hres_*` and `in_lres_*` are per-member fields (sourced from
    enfo_o320_..._mem1to10_..._sfc_y.grib and similar), so each ensemble member must
    be evaluated against its own reference field. The legacy single-member loader
    (`_load_bundle_truth_and_input`) used `member=1` only and broadcast the result —
    that introduced a systematic NMSE bias and TC-reach divergence vs manual_inference,
    which loads each member's bundle separately.

    Returns a dataset with:
      - y: dims (member, weather_state, grid_point_hres)
      - x: dims (member, weather_state, grid_point_lres)
      - lat_hres/lon_hres/lat_lres/lon_lres coord arrays (taken from member 1)
    or None if the first member's bundle is unavailable.
    """
    import xarray as xr

    per_member: list[xr.Dataset] = []
    for m in members:
        ds_m = _load_bundle_truth_and_input(
            bundle_dir, bundle_filename_tpl, date, step, weather_states, member=m,
        )
        if ds_m is None:
            LOG.warning(
                "Per-member bundle missing for member=%d (date=%s step=%d); aborting per-member load.",
                m, date, step,
            )
            return None
        per_member.append(ds_m)

    # Stack along a new `member` dim. Coord arrays are identical across members
    # (same grid), so take from member 1.
    coord_vars = {
        name: per_member[0][name]
        for name in ("lat_hres", "lon_hres", "lat_lres", "lon_lres")
        if name in per_member[0]
    }

    result: dict = {}
    if all("y" in ds for ds in per_member):
        result["y"] = xr.concat(
            [ds["y"] for ds in per_member], dim="member",
        ).assign_coords(member=("member", list(members)))
    if all("x" in ds for ds in per_member):
        result["x"] = xr.concat(
            [ds["x"] for ds in per_member], dim="member",
        ).assign_coords(member=("member", list(members)))

    return xr.Dataset({**result, **coord_vars})
