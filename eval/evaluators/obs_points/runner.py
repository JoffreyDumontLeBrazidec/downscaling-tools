"""obs_points run(): one pass over the prediction files, scores at the stations, raw tables only (no figures)."""
from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.shared.edge_strip import resolve_box_edge_deg
from eval.shared.native_input import native_spacing_km
from eval.shared.precip.sources import is_degenerate_channel
from eval.discovery.predictions import find_predictions
from eval.evaluators.obs_points.core.scores import _wmean, ensemble_scores, rank_counts, seeps
from eval.evaluators.obs_points.core.stations import (
    StationMatcher, analysis_column, analysis_departure_ok, density_kernel_sums, density_weights,
    density_weights_from_sums, height_masks, limits_of, load_cache,
    load_seeps_clim, region_masks, resolve_cache, xyz,
)
from eval.evaluators.obs_points.core.summary import DEFAULT_PAIRS, SSR_NOTE, paired, summarise, write_summary_md
from eval.shared.provenance import (
    ENSEMBLE_RULE, SINGLE_FIELD, ensemble_construction, is_single_input, members_differ, provenance,
)

LOG = logging.getLogger(__name__)

DEFAULT_VARS = ("2t", "10ff", "msl", "tp")
# quaver's own domains (vtbconf domains.yaml; bounds included): the cells of the ECMWF station scorecards
QUAVER_REGIONS = {"e2box": [11.0, 69.0, -79.0, 39.0], "europe": [35.0, 75.0, -12.5, 42.5]}
DEFAULT_REGIONS = {
    "all": None,
    **QUAVER_REGIONS,
    "40-70N": [40.0, 70.0, -180.0, 180.0],
    "25-40N": [25.0, 40.0, -180.0, 180.0],
    "10-25N": [10.0, 25.0, -180.0, 180.0],
}
# Subsets of "all" by |model orography (cache column model_height_column, default h_o1280) - station height|,
# in metres, [lo, hi).
DEFAULT_HEIGHT_CLASSES = {"all_dz<100m": [0.0, 100.0], "all_dz>=300m": [300.0, 1.0e9]}
DEFAULT_THRESHOLDS = (5.0, 10.0, 20.0)  # mm per 12 h
DEFAULT_RADII = (0.0, 18.0, 36.0)  # km, tp only; 0 = the nearest grid point
LAPSE_RATE = 0.0065  # K/m, quaver
MM = 1000.0

# Kind of each row as it is written into the tables. The input and the truth are ensembles when the file carries
# their members (x_interp_members / y_members, or a member axis on x_interp / y whose members differ, as the
# ENS-member files of 4 Nov 2026 do); otherwise single fields, whose "fair CRPS" is the MAE of one field and is
# not comparable with an ensemble's (audit 5 Nov 2026, D4; rule 34(e)). HRES (STVL) is always a single field.
ROW_KIND = {"model": "ensemble", "input": "single field", "truth": "single field", "hres": "single field"}
ENSEMBLE_KIND = {"input": "ensemble (input members)", "truth": "ensemble (truth members)"}
# Variables that cannot be negative: a spread baseline is clipped at 0 after the anomalies are rescaled
NON_NEGATIVE = ("10ff", "tp")
BASELINE_KIND = "ensemble (spread baseline)"


def spread_baseline_rows(vals: dict, spec: dict, *, non_negative: bool = False) -> tuple[dict, dict]:
    """Spread baselines built from the scored rows of one valid time (opt-in, eval config ``spread_baselines``).
    They answer one question: how much of a fair CRPS gain over the input is spread that needs no model
    (docs epics/misc/20261201_four_lane_problem_map.md R1; first used on the AIFS-ENS lane, where the input with
    its anomalies times 1.5 beat the model on every variable, 14 starts).

    ``vals``: row -> (M, n) station values (single fields (n,) are skipped). ``spec``:

    - ``inflate``: {row: [k, ...]} -> row ``<row>_x<k>`` = ensemble mean + k * (members - mean); the mean and
      so the ensemble-mean RMSE are those of ``row``, only the spread changes (k = 1 is the row itself);
    - ``swap``: [[mean_row, spread_row], ...] -> row ``<mean_row>_mean_<spread_row>_spread`` = mean of the first
      row + member anomalies of the second (one row's accuracy with the other's spread). ``true`` stands for
      [["model", "input"], ["input", "model"]].

    Returns (rows, parents): the new rows and, per new row, the rows it is built from (its station set is the
    intersection of theirs). Non-negative variables are clipped at 0, which moves the mean slightly."""
    def ens(row):
        x = vals.get(row)
        return x if x is not None and x.ndim == 2 and x.shape[0] > 1 else None

    out, parents = {}, {}

    def add(name, x, par):
        out[name] = np.maximum(x, 0.0) if non_negative else x
        parents[name] = par

    for row, factors in (spec.get("inflate") or {}).items():
        x = ens(row)
        if x is None:
            continue
        mean = x.mean(0)
        for k in factors:
            add(f"{row}_x{float(k):g}", mean + float(k) * (x - mean), (row,))
    for a, b in spec.get("swap") or ():
        xa, xb = ens(a), ens(b)
        if xa is not None and xb is not None:
            add(f"{a}_mean_{b}_spread", xa.mean(0) + (xb - xb.mean(0)), (a, b))
    return out, parents


def rank_seed(base: dict, row: str) -> int:
    """Seed of the random tie-breaking in the rank histogram, fixed per (var, variant, radius, region, lead,
    date, row), so a rerun gives the same counts and two rows never share one random stream."""
    import zlib

    key = "|".join(str(base[k]) for k in ("var", "variant", "radius_km", "region", "lead", "date")) + "|" + row
    return zlib.crc32(key.encode())


def file_provenance(ds, n_model: int) -> dict:
    """What the prediction file says about its rows: the model ensemble's construction (file attributes
    ``member_mode`` / ``competitor_row`` of the member kit, ``source_bundle`` of eval.cli predict, or whether the
    per-member inputs differ) and which of the input and truth rows come as ensembles. ``ds`` is an open
    netCDF4.Dataset."""
    attrs = {k: ds.getncattr(k) for k in ds.ncattrs()}
    n = ds["lat_hres"].size
    ens, differ = {}, {}
    for row, names in (("input", ("x_interp_members", "x_interp")), ("truth", ("y_members", "y"))):
        differ[row] = None  # None: the file carries one field only (no member axis, or members fewer than M)
        for name in names:
            if name in ds.variables:
                a = member_sample(ds[name], n)
                if a.shape[0] == n_model and n_model > 1:
                    differ[row] = members_differ(a)
                break
        ens[row] = bool(differ[row])
    bundles = None
    if "source_bundle" in ds.variables:
        bundles = [str(b) for b in np.asarray(ds["source_bundle"][:]).reshape(-1)]
    return {"attrs": attrs, "ensemble_rows": ens,
            "model": ensemble_construction(attrs, n_model, input_members_differ=differ["input"],
                                           source_bundles=bundles)}


SAMPLE_POINTS = 4096
SAMPLE_BLOCKS = 64


def member_sample(var, n_points: int, n_sample: int = SAMPLE_POINTS, n_blocks: int = SAMPLE_BLOCKS) -> np.ndarray:
    """(members, points, channels) of the first sample of a netCDF variable at up to ``n_sample`` grid points:
    enough to tell whether the members differ, without reading the whole array as float64.

    The points are ``n_blocks`` runs of consecutive grid points, evenly spaced in index order; a grid of at most
    ``n_sample`` points is read whole. Evenly spaced single points (the code before 19 Dec 2026) made the library
    read nearly the whole variable: on an O1280 file the points are ~50 kB apart, less than the HDF5 read buffer,
    so every point was its own read, 7.6 s a call on Atos (job 30015063). 64 runs make about 64 reads per member
    (cold read of a synthetic 2.1 GB O1280 file, 10 members: 1.66 s -> 0.07 s). On an octahedral grid each run is
    an arc of one latitude ring, so a difference confined to a lat/lon box (even Europe-sized boxes are hit, but
    a 10 x 10 degree box can be missed) may not be seen; the members this tests (different inputs, or copies of
    one input) differ everywhere or nowhere."""
    ax = next((i for i, d in enumerate(var.dimensions) if i > 0 and var.shape[i] == n_points), None)
    if ax is None:
        raise ValueError(f"{var.name}: no axis of {n_points} grid points in {var.dimensions}")
    k = min(n_sample, n_points)
    nb = 1 if k == n_points else max(1, min(n_blocks, k))
    sizes = np.diff(np.linspace(0, k, nb + 1).astype(int))
    starts = np.linspace(0, n_points - sizes.max(), nb).astype(int)
    parts = []
    for s0, m in zip(starts, sizes):
        sel = [0] + [slice(None)] * (var.ndim - 1)
        sel[ax] = slice(int(s0), int(s0 + m))
        parts.append(np.asarray(var[tuple(sel)], np.float64))
    a = np.concatenate(parts, axis=ax - 1)
    return a.reshape(-1, k, var.shape[-1])


def read_fields(path, variables, *, ensembles: bool = True, native_input: bool = True):
    """lat, lon (-180..180), {var: {"truth": (n,) or (M, n), "input": (n,) or (M, n), "model": (M, n)}} in
    observation units: 2t K, 10ff m/s (from 10u/10v), msl Pa, tp mm (file metres x 1000, clipped at 0), and the
    file's provenance (``file_provenance``). The input and the truth come as ensembles when the file carries
    their members (``x_interp_members`` / ``y_members``, or a member axis on ``x_interp`` / ``y`` with M members
    that differ); with ``ensembles=False``, or otherwise, member 0 (the control)."""
    import netCDF4

    out = {}
    with netCDF4.Dataset(str(path)) as ds:
        ds.set_auto_mask(False)
        ws = [str(s) for s in ds["weather_state"][:]]
        lat = np.asarray(ds["lat_hres"][:], np.float64)
        lon = np.asarray(ds["lon_hres"][:], np.float64)
        n = lat.size
        prov = file_provenance(ds, int(ds["y_pred"].shape[1]))
        if not ensembles:
            prov["ensemble_rows"] = {"input": False, "truth": False}
        # The input is scored on ITS OWN grid (owner, 9 Nov 2026, standing rule 41): the native low-resolution
        # field ``x`` on lat_lres/lon_lres, nearest native point to the station, as quaver does. Interpolating
        # it to the high-resolution grid first smooths the members, narrows their spread and flatters the model
        # (6 h tp: +5 % against the interpolated input, 0 % against quaver's native input, note s19.7).
        # ``x_interp`` is used only when the file has no native input, and the provenance says so.
        native = native_input and "x" in ds.variables and "lat_lres" in ds.variables
        in_n = int(ds["lat_lres"].size) if native else n
        src = {"model": "y_pred",
               "input": "x" if native else ("x_interp_members" if "x_interp_members" in ds.variables else "x_interp"),
               "truth": "y_members" if "y_members" in ds.variables else "y"}
        # a file may carry no truth at all (a period without a high-resolution truth, e.g. an out-of-sample
        # ensemble read): the truth row is then left out and the model and input rows are scored alone
        has_truth = src["truth"] in ds.variables
        prov["truth_absent"] = not has_truth
        if native:
            a = member_sample(ds["x"], in_n)
            m = int(ds["y_pred"].shape[1])
            prov["ensemble_rows"]["input"] = bool(ensembles and a.shape[0] == m and m > 1 and members_differ(a))
            prov["input_grid"] = {"source": "x (native input grid)", "points": in_n,
                                  "lat": np.asarray(ds["lat_lres"][:], np.float64),
                                  "lon": np.asarray(ds["lon_lres"][:], np.float64)}
        else:
            prov["input_grid"] = {"source": f"{src['input']} (input interpolated to the output grid; no native x "
                                            "in the file)", "points": n, "lat": None, "lon": None}

        def get(row, ch):
            nn = in_n if row == "input" else n
            a = np.asarray(ds[src[row]][0, ..., ws.index(ch)], np.float64).reshape(-1, nn)
            return a if row == "model" or prov["ensemble_rows"].get(row) else a[0]

        def triple(ch):
            rows = {"input": get("input", ch), "model": get("model", ch)}
            if has_truth:
                rows["truth"] = get("truth", ch)
            return rows

        for v in variables:
            if v == "10ff":
                if "10u" in ws and "10v" in ws:
                    u, w = triple("10u"), triple("10v")
                    out[v] = {k: np.hypot(u[k], w[k]) for k in u}
            elif v in ws:
                out[v] = triple(v)
                if v == "tp":
                    out[v] = {k: np.clip(a, 0.0, None) * MM for k, a in out[v].items()}
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    g = prov["input_grid"]
    if g["lon"] is not None:
        g["lon"] = np.where(g["lon"] > 180.0, g["lon"] - 360.0, g["lon"])
    return lat, lon, out, prov


def input_height_column(lat, lon) -> str:
    """Guess of the cache column of the input model's height at the station, from the native input grid's point
    spacing: ``h_o1280`` near O1280's (about 7 km), ``h_o320`` near O320's (about 28 km). Only a guess: on the
    9 km lane the input is the eefh hindcast, whose own O320 orography (``h_o320_eefh``) is much smoother than
    ``h_o320`` (the O1280 orography interpolated to O320); set ``input_height_column`` in the lane block. A grid
    coarser than O320 (O96: about 92 km) has no cache column and is an error."""
    km = native_spacing_km(lat, lon)
    if km < 20.0:
        return "h_o1280"
    if km < 50.0:
        return "h_o320"
    raise ValueError(f"obs_points: the native input grid is coarser than O320 ({km:.0f} km between points); no "
                     "cache column holds its orography. Add one with `obs fetch --add-height <name>=<orography>` "
                     "and set input_height_column: h_<name> in the lane block")


def input_max_km(lat, lon, cfg) -> float:
    """Largest distance from a station to its nearest native input point for the input row to have a value:
    ``input_max_km`` when set, else unlimited on a global grid (quaver reads a global input GRIB everywhere) and
    the coarsest point spacing on a regional grid (a station outside the input box has no value there)."""
    if cfg.get("input_max_km") is not None:
        return float(cfg["input_max_km"])
    from eval.shared.edge_strip import is_global

    if is_global(lat, lon):
        return float("inf")
    return float(max(cfg["max_km"], native_spacing_km(lat, lon, coarsest=True)))


def degenerate_input(a) -> bool:
    """True when an input channel carries no data: all NaN, all zero (``is_degenerate_channel``; e.g. tp on the
    prepml 4 km route, an output-only channel) or one constant value."""
    a = np.asarray(a, np.float64)
    if is_degenerate_channel(a):
        return True
    f = a[np.isfinite(a)]
    return bool(f.max() == f.min())


def require_column(obs: dict, column: str, key: str, cache_dir) -> None:
    """Stop with a clear message when an obs file of the cache lacks a configured height column."""
    lacking = sorted(v for v, o in obs.items() if column not in o.columns)
    if lacking:
        raise ValueError(f"obs_points: {key} {column!r} is not in the cache {cache_dir} (obs files of {lacking}); "
                         f"add it with `python3 -m eval.cli obs fetch --add-height {column[2:]}=<orography GRIB or "
                         f"zarr> --out {cache_dir}`, or set {key} to a column the cache has")


def note_height_guess(log: list, column: str, how: str, obs: dict) -> None:
    """WARNING for an input height column that the lane block did not set."""
    log.append(f"WARN input row 2t height correction uses cache column {column} ({how}); set input_height_column "
               "in the lane block (h_o320_eefh on the 9 km lane, h_o1280 on the 4 km lane)")
    for v, o in obs.items():
        if column not in o.columns:
            raise ValueError(f"obs_points: the input height column {column!r} is not in the cache (obs_{v}.csv); "
                             "set input_height_column")


def row_kinds(prov: dict) -> dict:
    """Row name -> kind written into the tables, for one file's provenance."""
    kinds = dict(ROW_KIND)
    for row, is_ens in prov.get("ensemble_rows", {}).items():
        if is_ens:
            kinds[row] = ENSEMBLE_KIND[row]
    return kinds


def _hres_at(hres, date, lead, o):
    """HRES value and HRES model height at the sample's stations, or (None, None) when STVL had nothing."""
    if hres is None:
        return None, None
    h = hres[(hres.date == date) & (hres.lead.astype(int) == int(lead))]
    if h.empty:
        return None, None
    h = h.drop_duplicates(subset=["stnid"]).set_index("stnid")
    return (o.stnid.map(h.hres).to_numpy(np.float64),
            o.stnid.map(h.hres_elevation).to_numpy(np.float64) if "hres_elevation" in h else None)


def hres_tp_in_metres(hr, ov) -> bool:
    """The A0 audit, decided once per run on pooled values: HRES tp from STVL looks like metres when its maximum
    is below 1 and its mean is below 1 % of the mean of the wet observations (> 1 mm). False when there is no
    wet observation or no HRES value (nothing to decide on)."""
    hr, ov = np.asarray(hr, np.float64), np.asarray(ov, np.float64)
    wet = ov[np.isfinite(ov) & (ov > 1.0)]
    if not np.isfinite(hr).any() or not wet.size:
        return False
    return bool(np.nanmax(hr) < 1.0 and np.nanmean(hr) < 0.01 * wet.mean())


def tp_window_check(fields, obs_v, matcher, *, date, lead, cfg, log=None, input_matcher=None):
    """The A0 accumulation-window audit, at the nearest grid point: correlation of the truth, the input and the
    ensemble mean with the station tp of the 12 h window ending at valid time (corr_valid) and of the window
    before (corr_prev, observations valid 12 h earlier), on the stations that report both windows (joined on
    station id, so both correlations use the same stations and the same forecast values). The file's tp must
    match the window ending at valid time, so corr_valid should be the larger; prev_better flags the dates
    where it is not. Skipped with a log line when a window has no observations, fewer than min_stations
    stations report both, or a series is constant."""
    import pandas as pd

    log = [] if log is None else log
    valid = pd.Timestamp(date) + pd.Timedelta(hours=int(lead))
    prev = valid - pd.Timedelta(hours=12)
    o = obs_v[obs_v.valid == valid.strftime("%Y%m%d%H")]
    op = obs_v[obs_v.valid == prev.strftime("%Y%m%d%H")]
    if o.empty or op.empty:
        log.append(f"window audit skipped for {date} +{lead} h: no station tp at "
                   f"{(valid if o.empty else prev):%Y%m%d%H}")
        return []
    j = o[["stnid", "lat", "lon", "obs"]].drop_duplicates(subset=["stnid"]).merge(
        op[["stnid", "obs"]].drop_duplicates(subset=["stnid"]), on="stnid", suffixes=("", "_prev"))
    idx, keep = matcher.match(j.lat.to_numpy(), j.lon.to_numpy(), cfg["max_km"])
    j, idx = j[keep], idx[keep]
    if len(j) < cfg["min_stations"]:
        log.append(f"window audit skipped for {date} +{lead} h: {len(j)} stations report both windows")
        return []
    ov, opv = j.obs.to_numpy(np.float64), j.obs_prev.to_numpy(np.float64)
    idx_in = idx if input_matcher is None else input_matcher.match(j.lat.to_numpy(), j.lon.to_numpy(), np.inf)[0]
    out = []
    for row in ("truth", "input", "model"):
        if row not in fields:  # a degenerate input channel is not a row (run())
            continue
        f = fields[row]
        x = (f.mean(0) if f.ndim == 2 else f)[idx_in if row == "input" else idx]
        if x.std() == 0 or ov.std() == 0 or opv.std() == 0:
            log.append(f"window audit skipped for {date} +{lead} h {row}: a constant series")
            continue
        cv, cp = float(np.corrcoef(x, ov)[0, 1]), float(np.corrcoef(x, opv)[0, 1])
        out.append({"lead": int(lead), "date": str(date), "row": row, "corr_valid": cv, "corr_prev": cp,
                    "prev_better": bool(cp > cv), "n": int(ov.size)})
    return out


def row_analysis_columns(cfg: dict, input_h: str | None) -> dict:
    """Row -> cache column of the analysis that row's quaver analysis-departure check reads: the analysis at the
    nearest point of the row's OWN grid (quaver toss_with_analysis). Model and truth: the output grid
    (``model_height_column`` h_o1280 -> ``an``, h_o2560 -> ``an_o2560``); input: its native grid (``input_height_column``
    h_o320 / h_o320_eefh -> ``an_o320``, h_o1280 -> ``an``); HRES: ``an`` (O1280). ``analysis_columns`` in the lane
    block overrides any of them."""
    def grid_of(col):
        g = str(col or "h_o1280")[2:].split("_")[0]
        return analysis_column(g)

    out = {"model": grid_of(cfg.get("model_height_column")), "truth": grid_of(cfg.get("model_height_column")),
           "input": grid_of(input_h), "hres": "an"}
    out.update(cfg.get("analysis_columns") or {})
    return out


def score_valid(var, fields, obs_v, hres_v, matcher, *, date, lead, cfg, seeps_clim=None, hres_pool=None,
                kinds=None, input_matcher=None, input_h="h_o320"):
    """Rows of one variable, one date and one lead, scored as quaver scores them (``station_set: per_row``, the
    default): each row on ITS OWN station set, the stations where that row has a value (model and truth: nearest
    output-grid point within ``max_km`` and outside the box-edge strip; input: nearest point of its native grid
    within ``input_max_km``; HRES: where STVL has it) whose observation passes quaver's analysis-departure check
    on that row's grid (``row_analysis_columns``). quaver's europe cell, for one, scores the model inside the
    model box and a global input on the whole domain. With ``station_set: common`` every row is scored on the
    intersection of the rows' sets (the pre-27 Nov 2026 behaviour). The station-density weights of a row are
    computed over every observation of the valid time that passes that row's checks (``density_population:
    all``), scored or not, as quaver does, then restricted to the row's scored stations and renormalised.
    ``kinds`` (row -> kind, ``row_kinds``) labels each row; the input and truth rows are ensembles (M, n)
    when the file carried their members, else single fields (n,).
    With ``seeps_clim`` (24 h tp) the sample is restricted to stations with a SEEPS climatology whose dry-day
    probability is in [0.1, 0.85) (quaver's seeps_filter), and every row gets a ``seeps`` column: SEEPS of
    each member at each station, averaged over members and stations."""
    import pandas as pd

    kinds = kinds or ROW_KIND
    per_row = cfg.get("station_set", "per_row") == "per_row"
    valid = (pd.Timestamp(date) + pd.Timedelta(hours=int(lead))).strftime("%Y%m%d%H")
    o = obs_v[obs_v.valid == valid]
    an_cols = row_analysis_columns(cfg, input_h)
    base_var = var[:2] if var.startswith("tp") else var
    # quaver's density-weight population: every observation of the valid time in the cache that passes the row's
    # checks, scored or not
    pop = o if cfg.get("density_population", "all") == "all" else None
    clim = None
    if seeps_clim is not None:
        c = seeps_clim[seeps_clim.valid == valid].drop_duplicates(subset=["stnid"]).set_index("stnid")
        p1 = o.stnid.map(c.p1)
        o = o[(p1 >= 0.1) & (p1 < 0.85)]
    if o.empty:
        return [], [], 0
    o = o.reset_index(drop=True)
    slat, slon = o.lat.to_numpy(), o.lon.to_numpy()
    idx, keep = matcher.match(slat, slon, cfg["max_km"])
    if input_matcher is None:
        idx_in, keep_in = idx, keep
    else:  # the input's own nearest native point (rule 41)
        idx_in, keep_in = input_matcher.match(slat, slon, getattr(input_matcher, "max_km", np.inf))
        if not per_row:
            keep_in = keep
    o_keep = keep | keep_in if per_row else keep
    if not o_keep.any():
        return [], [], 0
    o, idx, keep, idx_in, keep_in = (o[o_keep].reset_index(drop=True), idx[o_keep], keep[o_keep], idx_in[o_keep],
                                     keep_in[o_keep])
    slat, slon = o.lat.to_numpy(), o.lon.to_numpy()
    if seeps_clim is not None:
        cc = c.loc[o.stnid]
        clim = (cc.t1.to_numpy(), cc.t2.to_numpy(), cc[[f"s{k}" for k in range(9)]].to_numpy())
    ov = o.obs.to_numpy(np.float64)
    hr, hel = _hres_at(hres_v, date, lead, o)
    if var.startswith("tp") and hr is not None and hres_pool is not None:
        hres_pool.setdefault(var, []).append((hr[keep], ov[keep]))  # the metres audit is decided once per run
    is_tp = var == "tp"
    # tp: the rain thresholds (mm per window); 10ff: the opt-in wind thresholds (m/s; default none). The score
    # columns are named by the value alone (twcrps20), so read them with the row's variable.
    thresholds = cfg["thresholds"] if is_tp else (cfg.get("wind_thresholds", ()) if var == "10ff" else ())
    radii = cfg["radii"] if is_tp else (0.0,)
    elev = o.elevation.to_numpy(np.float64)
    h_model = o[cfg.get("model_height_column", "h_o1280")].to_numpy(np.float64)  # orography of the output grid
    dz_abs = np.abs(h_model - elev)
    has_value = {"model": keep, "truth": keep, "input": keep_in, "hres": keep}
    an_ok = {k: analysis_departure_ok(o, base_var, col) for k, col in an_cols.items()}
    pop_an = ({k: analysis_departure_ok(pop, base_var, col) for k, col in an_cols.items()} if pop is not None else None)
    masks = region_masks(slat, slon, cfg["regions"])
    masks.update(height_masks(dz_abs, cfg["height_classes"]))
    rows, ranks = [], []
    kernel_sums: dict = {}   # population mask -> station-density kernel sums of every station
    for r in radii:
        ball = None if r == 0 else matcher.discs(idx, r)
        ball_in = ball if input_matcher is None or r == 0 else input_matcher.discs(idx_in, r)

        def at(a, ix=idx, bl=ball):
            if bl is None:
                return a[..., ix]
            if a.ndim == 1:
                return np.array([a[b].mean() for b in bl])
            return np.stack([a[:, b].mean(1) for b in bl], 1)

        vals = {"model": at(fields["model"])}
        if "truth" in fields:  # absent when the file has no truth (read_fields)
            vals["truth"] = at(fields["truth"])
        if "input" in fields:  # absent when the file's input channel is degenerate (all zero / NaN / constant)
            vals["input"] = at(fields["input"], idx_in, ball_in)
        if hr is not None and r == 0:
            vals["hres"] = hr
        variants = [("raw", vals)]
        if var == "2t" and r == 0 and cfg["lapse_rate"]:
            dz = {"model": h_model - elev, "truth": h_model - elev}
            if "input" in vals:
                dz["input"] = o[input_h].to_numpy() - elev
            if "hres" in vals:
                dz["hres"] = (hel if hel is not None else np.full(elev.size, np.nan)) - elev
            variants.append(("lapse", {k: x + cfg["lapse_rate"] * np.asarray(dz[k], np.float64) for k, x in vals.items()}))
        for tag, vv in variants:
            derived = {}
            if cfg.get("spread_baselines"):
                extra_rows, derived = spread_baseline_rows(vv, cfg["spread_baselines"],
                                                           non_negative=base_var in NON_NEGATIVE)
                vv = {**vv, **extra_rows}
                for k, par in derived.items():  # station set and checks: the intersection of the parents'
                    has_value[k] = np.logical_and.reduce([has_value[p] for p in par])
                    an_ok[k] = np.logical_and.reduce([an_ok[p] for p in par])
                    if pop_an is not None:
                        pop_an[k] = np.logical_and.reduce([pop_an[p] for p in par])
            ok = {}
            for k, x in vv.items():
                fin = np.isfinite(x).all(0) if x.ndim == 2 else np.isfinite(x)
                ok[k] = np.isfinite(ov) & fin & has_value[k] & an_ok[k]
            if not per_row:
                common = np.logical_and.reduce(list(ok.values()))
                ok = {k: common for k in ok}
            for reg, mreg in masks.items():
                base = dict(var=var, variant=tag, radius_km=float(r), region=reg, lead=int(lead), date=str(date))
                for k, x in vv.items():
                    m = mreg & ok[k]
                    if m.sum() < cfg["min_stations"]:
                        continue
                    w = None
                    if cfg["weighting"] == "station_density":
                        if pop is not None:
                            # one population per row: its kernel sums are computed once for every station and
                            # subset per region / height class / variant / radius (108 calls per file before,
                            # 77 % of a profiled run; same weights bit for bit)
                            key = pop_an[k].tobytes()   # rows that share a population share its sums
                            if key not in kernel_sums:
                                pp = pop[pop_an[k]]
                                kernel_sums[key] = density_kernel_sums(slat, slon, pp.lat.to_numpy(),
                                                                       pp.lon.to_numpy())
                            w = density_weights_from_sums(kernel_sums[key][m])
                        else:
                            w = density_weights(slat[m], slon[m])
                    ens = x[:, m] if x.ndim == 2 else x[m][None]
                    extra = {}
                    if clim is not None:
                        extra["seeps"] = _wmean(seeps(ens, ov[m], clim[0][m], clim[1][m], clim[2][m]).mean(0), w)
                    rows.append({**base, "row": k, "kind": BASELINE_KIND if k in derived else kinds[k],
                                 **ensemble_scores(ens, ov[m], thresholds, weights=w), **extra})
                    if ens.shape[0] > 1:
                        counts = rank_counts(ens, ov[m], seed=rank_seed(base, k))
                        ranks.append({**base, "row": k, "members": int(ens.shape[0]), "n": int(m.sum()),
                                      **{f"r{i}": int(c) for i, c in enumerate(counts)}})
    return rows, ranks, int(keep.sum())


def resolve_spread_baselines(spec) -> dict:
    if not spec:
        return {}
    unknown = set(spec) - {"inflate", "swap"}
    if unknown:
        raise ValueError(f"obs_points: spread_baselines takes 'inflate' and 'swap', not {sorted(unknown)}")
    inflate = {str(row): tuple(float(k) for k in ks) for row, ks in (spec.get("inflate") or {}).items()}
    bad = set(inflate) - {"model", "input", "truth"}
    if bad:
        raise ValueError(f"obs_points: spread_baselines.inflate rows are model, input, truth, not {sorted(bad)}")
    if any(k <= 0 for ks in inflate.values() for k in ks):
        raise ValueError("obs_points: spread_baselines.inflate factors must be positive")
    swap = spec.get("swap") or ()
    swap = (("model", "input"), ("input", "model")) if swap is True else tuple((str(a), str(b)) for a, b in swap)
    bad = {r for pair in swap for r in pair} - {"model", "input", "truth"}
    if bad or any(a == b for a, b in swap):
        raise ValueError(f"obs_points: spread_baselines.swap pairs two different rows of model, input, truth: {swap}")
    return {"inflate": inflate, "swap": swap}


def resolve_config(eval_config: dict) -> dict:
    regions = eval_config.get("regions")
    weighting = str(eval_config.get("weighting", "station_density") or "station_density")
    if weighting not in ("none", "station_density"):
        raise ValueError(f"obs_points: weighting must be 'none' or 'station_density', not {weighting!r}")
    station_set = str(eval_config.get("station_set", "per_row") or "per_row")
    if station_set not in ("per_row", "common"):
        raise ValueError(f"obs_points: station_set must be 'per_row' or 'common', not {station_set!r}")
    return {
        "vars": [str(v) for v in eval_config.get("vars", DEFAULT_VARS)],
        "regions": dict(DEFAULT_REGIONS if regions is None else regions),
        "height_classes": dict(eval_config.get("height_classes", DEFAULT_HEIGHT_CLASSES) or {}),
        "thresholds": tuple(float(t) for t in eval_config.get("thresholds", DEFAULT_THRESHOLDS)),
        "radii": tuple(float(r) for r in eval_config.get("radii", DEFAULT_RADII)),
        # fair twCRPS and Brier of 10ff above these speeds [m/s] (strong-wind tail; none by default)
        "wind_thresholds": tuple(float(t) for t in eval_config.get("wind_thresholds", ()) or ()),
        "max_km": float(eval_config.get("max_km", 15.0)),
        "box_edge_deg": resolve_box_edge_deg(eval_config),
        "lapse_rate": float(eval_config.get("lapse_rate", LAPSE_RATE)),
        "min_stations": int(eval_config.get("min_stations", 30)),
        "weighting": weighting,
        "density_population": str(eval_config.get("density_population", "all")),
        # quaver: every row on its own station set (per_row); common = the intersection over rows
        "station_set": station_set,
        # row -> cache analysis column for quaver's analysis-departure check (default: row_analysis_columns)
        "analysis_columns": dict(eval_config.get("analysis_columns") or {}),
        # largest station-to-native-input-point distance [km]; default: unlimited on a global input grid, the
        # grid's coarsest point spacing on a regional one (a station outside a regional input box has no value)
        "input_max_km": (float(eval_config["input_max_km"]) if eval_config.get("input_max_km") is not None else None),
        "competitor_ensembles": bool(eval_config.get("competitor_ensembles", True)),
        # rule 41: score the input on its native grid (x, lat_lres/lon_lres); False only to reproduce old tables
        "native_input": bool(eval_config.get("native_input", True)),
        "seeps": bool(eval_config.get("seeps", True)),
        # the cache series scored as the model's tp: "tp" (12 h windows, the default) or e.g. "tp6" (6 h windows ending
        # at valid time, the 4 km lane whose files hold 6 h tp); anything but "tp" turns SEEPS and the 12 h window audit off
        "tp_obs_var": str(eval_config.get("tp_obs_var", "tp")),
        # cache column of the output grid's orography at the station, for the model and truth rows' 2t height
        # correction and the height classes: h_o1280 (the default, 9 km output) or e.g. h_o2560 (the 4 km lane;
        # added to a cache with `obs fetch --add-height o2560=<orography>`)
        "model_height_column": str(eval_config.get("model_height_column", "h_o1280")),
        # cache column of the INPUT model's orography at the station, for the input row's 2t height correction:
        # h_o320_eefh on the 9 km lane (the eefh hindcast's own O320 orography), h_o1280 on the 4 km lane.
        # Unset: guessed from the native grid spacing (input_height_column()) with a WARNING
        "input_height_column": (str(eval_config["input_height_column"])
                                if eval_config.get("input_height_column") else None),
        "dates": [str(d) for d in eval_config.get("dates", [])],
        "steps": [int(s) for s in eval_config.get("steps", [])],
        # opt-in spread baselines (spread_baseline_rows): {"inflate": {"input": [1.25, 1.5], "model": [0.8]},
        # "swap": [["truth", "model"]] or true}; extra rows of kind BASELINE_KIND in every table. Default: none
        "spread_baselines": resolve_spread_baselines(eval_config.get("spread_baselines")),
    }


def _grid_identity(matcher) -> dict:
    """What tells two matcher grids apart exactly (digest, distance limit) and approximately (the coordinates,
    for the same ``same_grid`` test as the serial loop)."""
    import hashlib

    h = hashlib.sha1(np.ascontiguousarray(matcher.lat, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(matcher.lon, dtype=np.float64).tobytes())
    return {"digest": h.hexdigest(), "max_km": getattr(matcher, "max_km", None), "lat": matcher.lat, "lon": matcher.lon}


def _serial_would_build_the_same(held: dict | None, first: dict | None) -> bool:
    """The serial loop arrives at a chunk holding the matcher ``held`` of the dates before; the chunk built its own
    on ``first``. Same matcher in both when the serial loop holds none or the chunk built none, when the two grids
    are bit-identical (the serial loop keeps its own, an identical one), or when they are not even close (the
    serial loop rebuilds on ``first`` too). Not the same in the one remaining case: close but not identical."""
    if held is None or first is None:
        return True
    if held["digest"] == first["digest"]:
        return held["max_km"] == first["max_km"]
    close = (held["lat"].size == first["lat"].size and np.allclose(held["lat"], first["lat"])
             and np.allclose(held["lon"], first["lon"]))   # StationMatcher.same_grid
    return not close


_CTX: dict = {}   # what the scoring of a chunk reads (cfg, obs, hres, seeps_clim); set by run() before any fork


def _score_chunk(preds) -> dict:
    """Score the files ``preds`` in order and return every accumulator of the loop (rows, ranks, log, ...).

    This is the file loop of ``run``. One call with every file is the serial run. With ``workers`` > 1, ``run``
    calls it once per start date in forked processes and merges the parts in date order (``_merge_chunks``);
    the state that crosses files (the 12 h tp of the lead before, for the 24 h SEEPS windows) never crosses a
    start date, so the parts are independent.
    """
    cfg, obs, hres, seeps_clim = (_CTX[k] for k in ("cfg", "obs", "hres", "seeps_clim"))
    rows, ranks, log, files, window, hres_pool = [], [], [], [], [], {}
    members = set()
    stations = defaultdict(list)
    matcher = input_matcher = None
    # the grid of the first station matcher this chunk builds while the serial loop could still hold an earlier
    # one ("first"), and of the matcher it ends with ("last"), per kind: what _merge_chunks needs to know whether
    # the serial loop, arriving with the matcher of the dates before, would have built the same one
    grids = {"output": {"first": None, "last": None}, "input": {"first": None, "last": None}}
    input_reset = False   # the input matcher was dropped at least once in this chunk (a file without native x)
    input_h, input_sources = cfg["input_height_column"], set()
    input_h_how = "config (input_height_column)" if input_h else None
    height_notes = 0   # times the input height column was guessed or changed inside this chunk
    degenerate = defaultdict(list)  # var -> files whose input channel carries no data
    constructions, kinds_seen = set(), {}
    prev = {}  # tp of the previous lead of the same date, for the 24 h windows of SEEPS
    for p in preds:
        lat, lon, fields, prov = read_fields(p.path, [v for v in cfg["vars"] if v in obs],
                                             ensembles=cfg["competitor_ensembles"], native_input=cfg["native_input"])
        g = prov["input_grid"]
        input_sources.add(g["source"])
        if g["lat"] is None:
            input_matcher = None
            input_reset, grids["input"]["last"] = True, None
            if not cfg["input_height_column"] and input_h_how is None:
                input_h, input_h_how = "h_o320", "assumed (no native x and no input_height_column)"
                note_height_guess(log, input_h, input_h_how, obs)
                height_notes += 1
        elif input_matcher is None or not input_matcher.same_grid(g["lat"], g["lon"]):
            # edge_deg=0: the station set (incl. the box-edge strip drop) is decided by the output-grid matcher
            # alone; the input matcher only gives each kept station its nearest native point (same stations)
            input_matcher = StationMatcher(g["lat"], g["lon"], 0.0)
            input_matcher.max_km = input_max_km(g["lat"], g["lon"], cfg)
            grids["input"]["last"] = _grid_identity(input_matcher)
            if grids["input"]["first"] is None and not input_reset:
                grids["input"]["first"] = grids["input"]["last"]
            if not cfg["input_height_column"]:
                guess = input_height_column(g["lat"], g["lon"])
                if guess != input_h:
                    input_h, input_h_how = guess, "guessed from the native grid spacing"
                    note_height_guess(log, input_h, input_h_how, obs)
                    height_notes += 1
        kinds = row_kinds(prov)
        if prov.get("truth_absent"):
            kinds.pop("truth", None)
            if not any("no truth" in x for x in log):
                log.append(NO_TRUTH_NOTE)
        constructions.add(prov["model"])
        for row, kind in kinds.items():
            kinds_seen.setdefault(row, set()).add(kind)
        if matcher is None or not matcher.same_grid(lat, lon):
            matcher = StationMatcher(lat, lon, cfg["box_edge_deg"])
            grids["output"]["last"] = _grid_identity(matcher)
            if grids["output"]["first"] is None:
                grids["output"]["first"] = grids["output"]["last"]
        for v in list(fields):
            if degenerate_input(fields[v]["input"]):
                degenerate[v].append(p.path.name)
                fields[v] = {k: a for k, a in fields[v].items() if k != "input"}
        for v, f in fields.items():
            members.add(int(f["model"].shape[0]))
            r, k, nst = score_valid(v, f, obs[v], hres.get(v), matcher, date=p.date, lead=p.step, cfg=cfg,
                                    hres_pool=hres_pool, kinds=kinds, input_matcher=input_matcher, input_h=input_h)
            if v == "tp" and cfg["tp_obs_var"] == "tp":
                window += tp_window_check(f, obs[v], matcher, date=p.date, lead=p.step, cfg=cfg, log=log,
                                          input_matcher=input_matcher)
            rows += r
            ranks += k
            stations[f"{v} +{p.step:03d}"].append(nst)
            if nst == 0:
                log.append(f"WARN no observations within {cfg['max_km']:g} km for {v} {p.date} +{p.step} h")
        if seeps_clim is not None and "tp" in fields:
            before = prev.get((p.date, p.step - 12))
            last = next(iter(prev), None)
            if last is not None and last[0] == p.date and p.step - last[1] != 12:
                log.append(f"WARN {p.date}: leads +{last[1]} and +{p.step} h are not 12 h apart; 24 h SEEPS windows "
                           "need consecutive 12 h files")
            if before is None and p.step >= 24:
                log.append(f"WARN {p.date}: no +{p.step - 12} h file, so no 24 h SEEPS window ending at +{p.step} h")
            if before is not None:
                f24 = {k: fields["tp"][k] + before[k] for k in fields["tp"] if k in before}
                r, k, nst = score_valid("tp24", f24, obs["tp24"], None, matcher, date=p.date, lead=p.step,
                                        cfg=cfg, seeps_clim=seeps_clim, kinds=kinds, input_matcher=input_matcher,
                                        input_h=input_h)
                rows += r
                ranks += k
                stations[f"tp24 +{p.step:03d}"].append(nst)
            prev = {(p.date, p.step): fields["tp"]}
        absent = [v for v in cfg["vars"] if v in obs and v not in fields]
        if absent:
            log.append(f"WARN {p.path.name}: no channel for {absent}")
        files.append(str(p.path))
        LOG.info("obs_points: scored %s +%03d h", p.date, p.step)
    return dict(rows=rows, ranks=ranks, log=log, files=files, window=window, hres_pool=hres_pool, members=members,
                stations=dict(stations), input_sources=input_sources, degenerate=dict(degenerate),
                constructions=constructions, kinds_seen=kinds_seen, input_h=input_h, input_h_how=input_h_how,
                grids=grids, input_reset=input_reset, height_notes=height_notes, height_note_first=bool(log) and "height correction uses" in log[0])


NO_TRUTH_NOTE = "NOTE the files carry no truth (no y): model and input rows only"


def _date_chunks(preds) -> list | None:
    """Files grouped by start date, in order; None when the files of one date are not next to each other."""
    chunks, seen = [], set()
    for p in preds:
        if chunks and chunks[-1][0].date == p.date:
            chunks[-1].append(p)
        elif p.date in seen:
            return None
        else:
            seen.add(p.date)
            chunks.append([p])
    return chunks


def _check_grids_in_order(parts) -> list:
    """Consume the parts in date order; mark each with ``grids_join`` (the serial loop, arriving with the matchers
    of the parts before, would hold the same ones) and drop its grid coordinates at once. The coordinates of a
    global 9 km grid are 100 MB per part: only the previous part's are kept, never all of them."""
    held = {"output": None, "input": None}
    done = []
    for q in parts:
        ok = True
        for kind in ("output", "input"):
            g = q["grids"][kind]
            ok = ok and _serial_would_build_the_same(held[kind], g["first"])
            if kind == "output":
                held[kind] = g["last"] or held[kind]
            else:   # a part that ended on a file without native x leaves the serial loop with no input matcher
                held[kind] = g["last"] if (g["last"] or q["input_reset"]) else held[kind]
        q["grids_join"], q["grids"] = ok, None
        done.append(q)
    return done


def _merge_chunks(parts: list[dict]) -> dict | None:
    """The parts of ``_score_chunk`` joined in order, equal to one serial call; None when equality is not certain.

    Two things in the serial loop depend on the files before: the note that the files carry no truth is written
    once, and the guessed input height column (with its note) is carried from file to file. The first is
    reproduced by keeping the note's first occurrence. The second is reproduced only in the plain case, where
    every part ends on the same column and wrote its note, if any, as its first log line; any other case
    (mixed grids in one folder) returns None and ``run`` scores serially. A third is the station matcher, kept
    from file to file while the grids are close: parts are joined unless a part's grid is close to, but not
    identical with, the grid the serial loop would arrive with (``_serial_would_build_the_same``).
    """
    first = parts[0]
    if any((q["input_h"], q["input_h_how"]) != (first["input_h"], first["input_h_how"]) for q in parts):
        return None
    if any(q["height_notes"] > 1 or (q["height_notes"] == 1 and not q["height_note_first"]) for q in parts):
        return None
    if len({q["height_notes"] for q in parts}) > 1:
        return None
    # the serial loop keeps a station matcher while the next grid is CLOSE to its own (same_grid, np.allclose), so
    # a part that built its matcher on a slightly different grid could match other points. A grid that is not even
    # close (another box per start date, as in the S24 paper folders) is rebuilt by the serial loop as well: fine.
    if not all(q["grids_join"] for q in parts):
        return None
    out = dict(rows=[], ranks=[], log=[], files=[], window=[], hres_pool={}, members=set(), stations=defaultdict(list),
               input_sources=set(), degenerate=defaultdict(list), constructions=set(), kinds_seen={},
               input_h=first["input_h"], input_h_how=first["input_h_how"])
    for i, q in enumerate(parts):
        log = q["log"][1:] if (i > 0 and q["height_notes"] == 1) else q["log"]   # the serial loop notes it once
        for line in log:
            if line == NO_TRUTH_NOTE and any("no truth" in x for x in out["log"]):   # the serial loop's own test
                continue
            out["log"].append(line)
        for k in ("rows", "ranks", "files", "window"):
            out[k] += q[k]
        for k in ("members", "input_sources", "constructions"):
            out[k] |= q[k]
        for k in ("stations", "degenerate"):
            for name, values in q[k].items():
                out[k][name] += values
        for v, pairs in q["hres_pool"].items():
            out["hres_pool"].setdefault(v, []).extend(pairs)
        for row, kinds in q["kinds_seen"].items():
            out["kinds_seen"].setdefault(row, set()).update(kinds)
    return out


def parse_workers(value) -> int | str:
    """'auto' or a whole number >= 1; anything else is a ValueError that names the accepted forms."""
    text = str(value).strip().lower()
    if text == "auto":
        return "auto"
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"workers takes a whole number >= 1 or 'auto', not {value!r}")
    return n


def resolve_workers(value, n_chunks: int) -> int:
    """Processes for the scoring: ``value`` (an int, or 'auto' = the CPUs of the Slurm task), at most one per
    start date. Default 1: each process holds one file's fields in memory, so more processes need more memory.
    A bad ``$EVAL_OBS_WORKERS`` warns and counts as 1; a bad explicit value is an error."""
    if value in (None, "", 0, "0"):
        try:
            value = parse_workers(os.environ.get("EVAL_OBS_WORKERS") or 1)
        except ValueError as exc:
            LOG.warning("obs_points: EVAL_OBS_WORKERS ignored (%s); scoring in 1 process", exc)
            value = 1
    else:
        value = parse_workers(value)
    if value == "auto":
        affinity = getattr(os, "sched_getaffinity", None)
        value = int(os.environ.get("SLURM_CPUS_PER_TASK") or (len(affinity(0)) if affinity else os.cpu_count() or 1))
    return max(1, min(int(value), n_chunks))


def _score_all(preds, workers) -> dict:
    """Every file scored: serially, or one start date per forked process with the parts merged in date order."""
    chunks = _date_chunks(preds)
    n = resolve_workers(workers, len(chunks) if chunks else 1)
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or 1)
    if n == 1:
        if chunks and len(chunks) > 1 and cpus > 1:
            LOG.info("obs_points: scoring %d start dates on 1 of %d CPUs; `workers` (obs score --workers N, or "
                     "EVAL_OBS_WORKERS=N|auto) scores N dates at a time with the same tables", len(chunks), cpus)
        return _score_chunk(preds)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    LOG.info("obs_points: scoring %d start dates in %d processes", len(chunks), n)
    from concurrent.futures.process import BrokenProcessPool

    try:
        with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("fork")) as pool:
            parts = _check_grids_in_order(pool.map(_score_chunk, chunks))
    except BrokenProcessPool as exc:
        raise RuntimeError(f"obs_points: a scoring process died (most often out of memory: {n} processes each hold "
                           "one file's fields); ask for more memory or lower `workers`") from exc
    except Exception as exc:  # noqa: BLE001
        # a part starts without the state of the dates before it (e.g. the guessed input height column), so it can
        # fail where the serial loop would not: the serial loop decides, and raises the real error if there is one
        LOG.warning("obs_points: a scoring process failed (%s: %s); scoring again serially", type(exc).__name__, exc,
                    exc_info=True)
        return _score_chunk(preds)
    merged = _merge_chunks(parts)
    if merged is None:
        LOG.warning("obs_points: the files change grid slightly or change input height column, so the parts cannot be "
                    "joined with certainty; scoring again serially")
        return _score_chunk(preds)
    return merged


def run(predictions_dir, lane_config: dict, eval_config: dict, *, output_dir=None, overwrite: bool = False,
        checkpoint=None, run_label: str = "", **kwargs) -> Path:
    import pandas as pd

    predictions_dir = Path(predictions_dir).expanduser().resolve()
    output_dir = Path(output_dir) if output_dir else predictions_dir / "evaluators" / "obs_points"
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"obs_points output exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = resolve_config(eval_config)
    cache_dir = resolve_cache(eval_config.get("cache"))
    if cfg["tp_obs_var"] != "tp":
        cfg["seeps"] = False
    load_vars = [cfg["tp_obs_var"] if v == "tp" else v for v in cfg["vars"]] + (["tp24"] if cfg["seeps"] else [])
    obs, hres, cache_meta = load_cache(cache_dir, load_vars)
    if cfg["tp_obs_var"] != "tp" and "tp" in cfg["vars"]:
        lo_tp, hi_tp = limits_of("tp")
        if cfg["tp_obs_var"] in obs:
            o_tp = obs.pop(cfg["tp_obs_var"])
            obs["tp"] = o_tp[(o_tp.obs >= lo_tp) & (o_tp.obs <= hi_tp)]
        if cfg["tp_obs_var"] in hres:
            hres["tp"] = hres.pop(cfg["tp_obs_var"])
        LOG.info("obs_points: model tp scored against the cache series %s", cfg["tp_obs_var"])
    seeps_clim = load_seeps_clim(cache_dir) if cfg["seeps"] and "tp24" in obs and "tp" in cfg["vars"] else None
    if cfg["seeps"] and seeps_clim is None:
        LOG.info("obs_points: no 24 h tp or SEEPS climatology in the cache; SEEPS skipped")
    require_column(obs, cfg["model_height_column"], "model_height_column", cache_dir)
    if cfg["input_height_column"]:
        require_column(obs, cfg["input_height_column"], "input_height_column", cache_dir)
    missing_vars = [v for v in cfg["vars"] if v not in obs]
    if missing_vars:
        LOG.warning("obs_points: no observations in %s for %s", cache_dir, missing_vars)
    preds = [p for p in find_predictions(predictions_dir)
             if (not cfg["dates"] or p.date in cfg["dates"]) and (not cfg["steps"] or p.step in cfg["steps"])]
    if not preds:
        raise FileNotFoundError(f"No prediction files to read in {predictions_dir}")

    _CTX.update(cfg=cfg, obs=obs, hres=hres, seeps_clim=seeps_clim)
    try:
        got = _score_all(preds, kwargs.get("workers") or eval_config.get("workers"))
    finally:
        _CTX.clear()
    rows, ranks, log, files, window, hres_pool = (got[k] for k in ("rows", "ranks", "log", "files", "window",
                                                                    "hres_pool"))
    members, stations, input_sources, degenerate = (got[k] for k in ("members", "stations", "input_sources",
                                                                      "degenerate"))
    constructions, kinds_seen, input_h, input_h_how = (got[k] for k in ("constructions", "kinds_seen", "input_h",
                                                                         "input_h_how"))
    if not rows:
        raise RuntimeError("obs_points: no station sample reached min_stations; nothing scored")
    for v, names in sorted(degenerate.items()):
        log.append(f"WARN input row of {v} dropped in {len(names)} of {len(files)} files: the input channel carries "
                   "no data (all zero, all NaN or constant, e.g. an output-only channel); the other rows are scored")
    for src_name in sorted(input_sources):
        if "interpolated" in src_name:
            log.append(f"WARN input row = {src_name}: rule 41 says the input is scored on its own grid; this "
                       "file set carries no native x, so the input row is smoothed and its scores are not quotable "
                       "against the model")
    if len(constructions) > 1:
        log.append(f"WARN the files disagree on how the model ensemble was built: {sorted(constructions)}")
    construction = sorted(constructions)[0]
    if is_single_input(construction):
        log.append(f"WARN model row = {construction}. {ENSEMBLE_RULE}")
    for row, ks in kinds_seen.items():
        if len(ks) > 1:
            log.append(f"WARN row {row} is an ensemble in some files and a single field in others: {sorted(ks)}")
    row_kind = {row: sorted(ks)[0] for row, ks in kinds_seen.items()}
    competitor = {row: (ENSEMBLE_KIND[row] if row_kind[row].startswith("ensemble") else SINGLE_FIELD)
                  for row in ("input", "truth") if row in row_kind}
    if "hres" in set(r["row"] for r in rows):
        competitor["hres"] = SINGLE_FIELD
    for row in ("input", "truth"):
        if competitor.get(row, "").startswith("single field"):
            log.append(f"WARN the {row} row is a single field (the files carry no {row} members): its fair CRPS is "
                       "the MAE of one field; compare it with the model's ensemble mean only (rule 34(e))")

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "scores_per_date.csv", index=False)
    for v, pairs in hres_pool.items():
        hr, ov = np.concatenate([a for a, _ in pairs]), np.concatenate([b for _, b in pairs])
        if hres_tp_in_metres(hr, ov):
            log.append(f"WARN HRES {v} looks like metres over the run (max {np.nanmax(hr):.3g}, mean {np.nanmean(hr):.3g}; "
                       f"mean of the observations above 1 mm {ov[ov > 1].mean():.3g} mm)")
    if window:
        w = pd.DataFrame(window)
        w.to_csv(output_dir / "tp_window_check.csv", index=False)
        ws = w.groupby(["lead", "row"]).agg(corr_valid=("corr_valid", "mean"), corr_prev=("corr_prev", "mean"),
                                            dates=("corr_valid", "count"), dates_prev_better=("prev_better", "sum"),
                                            mean_n=("n", "mean")).reset_index()
        ws.to_csv(output_dir / "tp_window_summary.csv", index=False)
        for r in ws[ws.corr_prev > ws.corr_valid].itertuples():
            log.append(f"WARN tp window: at +{r.lead} h the {r.row} correlates better with the 12 h window before "
                       f"valid time ({r.corr_prev:.3f}) than with the window ending at it ({r.corr_valid:.3f})")
    pd.DataFrame(ranks).to_csv(output_dir / "rank_hist.csv", index=False)
    summ = summarise(df)
    summ.to_csv(output_dir / "summary.csv", index=False)
    # every spread baseline is paired with the model row, date by date
    baseline_rows = sorted(set(df.loc[df.kind == BASELINE_KIND, "row"]))
    pr = paired(df, DEFAULT_PAIRS + tuple(("model", r) for r in baseline_rows))
    pr.to_csv(output_dir / "paired.csv", index=False)
    meta = {
        "evaluator": "obs_points", "predictions_dir": str(predictions_dir),
        "run_label": str(run_label or eval_config.get("run_label") or predictions_dir.name),
        "cache_dir": str(cache_dir), "cache_meta": cache_meta,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "members": sorted(members), "dates": sorted({p.date for p in preds}), "steps": sorted({p.step for p in preds}),
        "files": files, "stations_per_file": {k: v for k, v in sorted(stations.items())},
        "rows": {k: row_kind.get(k) or ROW_KIND.get(k) or str(df.loc[df.row == k, "kind"].iloc[0])
                 for k in sorted(set(df.row))},
        "input_source": sorted(input_sources), "tp_obs_var": cfg["tp_obs_var"], "input_height_column": input_h,
        "dates_scored": sorted(set(df.date.astype(str))), "spread_skill": SSR_NOTE,
        "model_height_column": cfg["model_height_column"], "input_height_column_from": input_h_how,
        "degenerate_input": {v: names for v, names in sorted(degenerate.items())},
        "provenance": provenance(
            verifying_field=f"station observations (SYNOP / STVL cache {cache_dir.name}; nearest output-grid point "
                            f"within {cfg['max_km']:g} km for model and truth, nearest point of the input's own grid "
                            f"for the input ({'; '.join(sorted(input_sources))}); 2t lapse {cfg['lapse_rate']:g} K/m "
                            "on the 'lapse' variant)",
            against_observations=True,
            ensemble=construction, competitor_rows=competitor,
            weight_form=("unweighted mean over stations" if cfg["weighting"] == "none"
                         else "quaver station-density weights over "
                              + ("every observation of the valid time passing the row's checks"
                                 if cfg["density_population"] == "all" else "the scored stations")
                              + " (weighted mean over stations)")
                        + f"; station set: {cfg['station_set']}",
            spread_form="spread = quaver's spread, root of the mean member variance with ddof 0 (= spread_q); "
                        "spread_rms = the same with ddof 1; spread_sd = mean member SD (ddof 1); "
                        "ssr_corrected = spread_rms / rmse_mean * sqrt((M+1)/M), " + SSR_NOTE + "; means over dates "
                        "as quaver's card (RMS over dates for rmse_mean and the spreads, plain mean otherwise); "
                        "SE = over dates",
            domain_bounds={**cfg["regions"], **{k: f"|{cfg['model_height_column']} - h_station| in {v} m"
                                                for k, v in cfg["height_classes"].items()}},
            dates=sorted({p.date for p in preds}),
            leads=sorted({p.step for p in preds}), members=sorted(members),
        ),
        "warnings": log,
    }
    (output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    (output_dir / "obs_points_log.txt").write_text("\n".join(log) + "\n")
    write_summary_md(summ, pr, meta, output_dir / "summary.md")
    for line in log:
        LOG.warning("obs_points: %s", line)
    return output_dir
