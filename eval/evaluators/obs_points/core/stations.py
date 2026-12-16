"""Station handling shared by every evaluator that scores against station observations
(obs_points, and the station part of precip_read): the cache files, the nearest-grid-point
match, regions, height classes and the optional station-density weights. Free of STVL, so it
runs on any cluster.

The cache is the directory ``eval.cli obs fetch`` writes (see ``core/fetch.py``): one
``obs_<var>.csv`` per variable (valid YYYYMMDDHH, lat, lon, stnid, elevation, obs, h_o1280,
h_o320), ``hres_<var>.csv`` where STVL holds the operational HRES at the stations, and
``cache_meta.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R_EARTH_KM = 6371.0

# quaver's toss.yaml hard limits (filter ``toss``, ObsFilters.Toss: keep hardmin <= v <= hardmax). tp has ONE key
# for every accumulation window: 0-900 mm. Read in quaver 3.8.1 on Atos, 27 Nov 2026
# (quaver/config/language/quaver/observations.xml, toss.yaml; docs T1/rmsef_compare_20261127.md s4). Until
# 27 Nov 2026 this table capped tp at 300 mm and so dropped 8 gross reports per 30 dates that quaver scores.
TP_LIMITS = (0.0, 900.0)
LIMITS = {"2t": (173.0, 333.0), "10ff": (0.0, 100.0), "msl": (80000.0, 110000.0), "tp": TP_LIMITS}
# quaver's analysis-departure limits (filter toss_with_analysis): |obs - analysis at the nearest point of the
# FORECAST'S OWN grid| above these is a gross error. Units K, m/s, Pa. tp has no analysis check.
ANL_DEP_MAX = {"2t": 30.0, "10ff": 40.0, "msl": 1000.0}


def limits_of(var):
    """quaver's hard limits of a cache variable; every tp series (tp, tp6, tp24, ...) shares the tp key."""
    if var in LIMITS:
        return LIMITS[var]
    if var.startswith("tp") and var[2:].isdigit():
        return TP_LIMITS
    return (-np.inf, np.inf)


def analysis_column(grid: str | None) -> str:
    """Cache column of the analysis read at the nearest point of ``grid`` (``o1280`` -> ``an``, the column every
    cache has; ``o320`` -> ``an_o320``, written by ``obs fetch --analysis-grids O1280,O320``)."""
    g = (grid or "o1280").lower()
    return "an" if g == "o1280" else f"an_{g}"


def analysis_departure_ok(obs_frame, var, column: str = "an"):
    """Mask of rows that pass quaver's analysis-departure check against the analysis in ``column``; all True when
    the cache lacks that column (caches written before 9 Nov 2026) or the variable has no limit."""
    lim = ANL_DEP_MAX.get(var)
    if lim is None or column not in obs_frame.columns:
        return np.ones(len(obs_frame), bool)
    an = obs_frame[column].to_numpy(np.float64)
    return ~np.isfinite(an) | (np.abs(obs_frame["obs"].to_numpy(np.float64) - an) <= lim)


def xyz(lat, lon):
    """Unit-sphere coordinates, so that nearest-neighbour search ignores longitude wrapping."""
    la, lo = np.radians(np.asarray(lat, np.float64)), np.radians(np.asarray(lon, np.float64))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def wrap_lon(lon):
    lon = np.asarray(lon, np.float64)
    return np.where(lon > 180.0, lon - 360.0, lon)


class StationMatcher:
    """Nearest grid point of each station on one fixed grid (quaver's ``nearestpoint``)."""

    def __init__(self, lat, lon, edge_deg: float | None = None):
        from scipy.spatial import cKDTree

        from eval.shared.edge_strip import DEFAULT_BOX_EDGE_DEG, box_edge_mask

        self.lat, self.lon = np.asarray(lat), wrap_lon(lon)
        self.tree = cKDTree(xyz(self.lat, self.lon))
        # stations whose nearest grid point lies in the box-edge strip of a regional grid are dropped
        # (slot-head edge artefact, docs ablation note s21); a global grid keeps every point
        self.edge_deg = DEFAULT_BOX_EDGE_DEG if edge_deg is None else float(edge_deg)
        self.inside = box_edge_mask(self.lat, self.lon, self.edge_deg)

    def same_grid(self, lat, lon) -> bool:
        return self.lat.size == np.size(lat) and np.allclose(self.lat, lat) and np.allclose(self.lon, wrap_lon(lon))

    def match(self, slat, slon, max_km: float):
        """Index of the nearest grid point and a mask of the stations within ``max_km`` of it and outside the edge strip."""
        dist, idx = self.tree.query(xyz(np.asarray(slat), np.asarray(slon)))
        return idx, (dist * R_EARTH_KM <= max_km) & self.inside[idx]

    def discs(self, idx, radius_km: float):
        """For each matched grid point, the grid points within ``radius_km`` of it (disc means)."""
        return self.tree.query_ball_point(xyz(self.lat[idx], self.lon[idx]), radius_km / R_EARTH_KM)


def load_obs(path, obs_max: float = TP_LIMITS[1]):
    """One observation CSV with values outside [0, obs_max] dropped; returns (frame, n dropped).
    Used by precip_read for its single tp file."""
    import pandas as pd

    obs = pd.read_csv(path, dtype={"valid": str})
    n_bad = int(((obs.obs < 0) | (obs.obs > obs_max)).sum())
    return obs[(obs.obs >= 0) & (obs.obs <= obs_max)], n_bad


def resolve_cache(cache) -> Path:
    """The cache directory: a path, or a list or mapping of candidate paths (one per cluster),
    of which the first that exists on this machine is used."""
    if cache is None:
        raise ValueError("obs_points: the lane block needs 'cache' (the directory written by `eval.cli obs fetch`)")
    cands = list(cache.values()) if isinstance(cache, dict) else ([cache] if isinstance(cache, (str, Path)) else list(cache))
    for c in cands:
        p = Path(str(c)).expanduser()
        if p.is_dir():
            return p
    raise FileNotFoundError(f"obs_points: no observation cache found among {cands}")


def load_cache(cache_dir, variables, *, analysis_check: bool = False) -> tuple[dict, dict, dict]:
    """(obs per var, hres per var, cache_meta) from a cache directory, with quaver's hard limits applied again.
    quaver's analysis-departure check depends on the forecast's grid (each row reads the analysis at its own
    nearest point), so obs_points applies it per row (``score_valid``); ``analysis_check=True`` applies it here
    against the O1280 analysis (column ``an``) for callers that score one grid only."""
    import pandas as pd

    cache_dir = Path(cache_dir)
    obs, hres = {}, {}
    for v in variables:
        p = cache_dir / f"obs_{v}.csv"
        if not p.exists():
            continue
        o = pd.read_csv(p, dtype={"valid": str, "stnid": str})
        lo, hi = limits_of(v)
        o = o[(o.obs >= lo) & (o.obs <= hi)]
        obs[v] = o[analysis_departure_ok(o, v)] if analysis_check else o
        h = cache_dir / f"hres_{v}.csv"
        if h.exists():
            hres[v] = pd.read_csv(h, dtype={"date": str, "stnid": str})
    meta_path = cache_dir / "cache_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return obs, hres, meta


def load_seeps_clim(cache_dir):
    """The SEEPS station climatology of the cache (``obs fetch --seeps``), or None."""
    import pandas as pd

    p = Path(cache_dir) / "seeps_clim_tp24.csv"
    return pd.read_csv(p, dtype={"valid": str, "stnid": str}) if p.exists() else None


def region_masks(lat, lon, regions: dict) -> dict:
    """name -> boolean mask; a region is None (everything) or [lat0, lat1, lon0, lon1], bounds included as in
    quaver's domains (vtbconf domains.yaml: south <= lat <= north, west <= lon <= east). Half-open before 27 Nov 2026."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    return {k: np.ones(lat.size, bool) if b is None else (lat >= b[0]) & (lat <= b[1]) & (lon >= b[2]) & (lon <= b[3])
            for k, b in regions.items()}


def height_masks(dz_abs, classes: dict) -> dict:
    """name -> mask on |model orography - station height|, classes given as [lo, hi) in metres."""
    dz_abs = np.asarray(dz_abs)
    return {k: (dz_abs >= float(lo)) & (dz_abs < float(hi)) for k, (lo, hi) in classes.items()}


def density_weights(lat, lon, pop_lat=None, pop_lon=None) -> np.ndarray:
    """quaver's station-density weights (Gaussian kernel, scale 0.75 degree), summing to one.
    The implementation is the one validated against vtb in eval/tools/obs_crps."""
    from eval.tools.obs_crps.obs_crps_compute import station_density_weights

    if pop_lat is not None:
        pop_lat, pop_lon = np.asarray(pop_lat), np.asarray(pop_lon)
    return station_density_weights(np.asarray(lat), np.asarray(lon), pop_lat=pop_lat, pop_lon=pop_lon)


def density_kernel_sums(lat, lon, pop_lat, pop_lon) -> np.ndarray:
    """Kernel sums of every station against one population; ``density_weights_from_sums(sums[m])`` then equals
    ``density_weights(lat[m], lon[m], pop_lat, pop_lon)`` bit for bit, for any subset ``m``."""
    from eval.tools.obs_crps.obs_crps_compute import station_kernel_sums

    return station_kernel_sums(np.asarray(lat), np.asarray(lon), pop_lat=np.asarray(pop_lat), pop_lon=np.asarray(pop_lon))


def density_weights_from_sums(sums) -> np.ndarray:
    from eval.tools.obs_crps.obs_crps_compute import weights_from_kernel_sums

    return weights_from_kernel_sums(sums)

