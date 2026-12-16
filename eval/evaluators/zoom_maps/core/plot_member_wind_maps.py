"""Zoom maps (called membermaps until 2026-09-29): EEFO input / ENFO truth / prediction arms.

Renders 10 m wind speed by default; ``--variable`` also takes ``msl`` (mean
sea level pressure), ``2t`` (2 m temperature), ``t_850`` (850 hPa temperature),
``z_500`` (500 hPa geopotential height) and ``tp`` (total precipitation, mm per
accumulation window) from the same files. See
``VARIABLES`` for the field table.

Renders the member-level case-inspection map set (one PNG per panel, shared
colour scale, projection and title style) that used to be produced by ad-hoc
scripts during the September-2025 j9f3/j95z review. Two source modes, freely
mixed in one invocation:

* ``--run key=<predictions_dir>`` — a directory of retrieved
  ``predictions_<date>_step<SSS>.nc`` files (the standalone
  ``eval.predict.prepml --retrieve`` output). ``x`` (EEFO O320 driver),
  ``y`` (embedded same-index ENFO member) and ``y_pred`` are read from the
  first run's file; every additional run contributes its own ``y_pred`` panel.
* ``--grib key=<file>`` — a GRIB file holding 10u/10v for ONE member
  (e.g. ``fdb read`` of an rd expver, or a MARS pull of od enfo/eefo),
  for steps that predictions files do not cover (typically step 0).

The embedded ``y`` is the *same-index* ENFO member — a genuine ENFO member,
but an independent realization from the EEFO driver (EEFO/ENFO are not
paired); the panel is labelled "Operational ENFO" accordingly.

The O1280 panels (truth, model, and O1280 GRIB panels) are drawn on the native
grid points with a triangulation and Gouraud shading, so a zoomed map shows no
grid-cell blocks; the O320 input panel keeps its nearest-neighbour cells, whose
coarseness is the point of showing it. The map box is drawn exactly as requested
(owner, 23 Nov 2026: no minimum size); ``--min-span`` widens a smaller box around
its centre only when asked, and the box drawn is then printed and written in the title.

``--layout scales`` and ``--layout fronts`` (``scale_maps.py``) draw the large-scale /
fine-scale split of the residuals against the input and the classic trough and front
view; ``--layout panels`` (the default) is the map set described above.

Diagnostic maps only — nothing here scores anything.

Canonical invocation: ``python -m eval.cli zoom_maps ...`` (also runnable as
``python -m eval.evaluators.zoom_maps.core.plot_member_wind_maps``).
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from eval.shared.edge_strip import inner_bounds, inside_bounds
from eval.shared.manifest import write_manifest

DEFAULT_EXTENT = (-45.0, 55.0, 27.0, 72.0)
DEFAULT_MARGIN = 8.0
DEFAULT_HRES_RES = 0.08
DEFAULT_LRES_RES = 0.28
DEFAULT_VMAX = 25.0
RENDER_DPI = 150  # house PNG resolution (eval.plotting.save_figure); kept for importers
_DPI = [RENDER_DPI]  # set from --dpi by run(); a list so the renderers read the current value
# Latitude scale factor for the nearest-neighbour lookup: reduced Gaussian
# rows are denser in latitude than longitude, so an isotropic lookup would
# smear rows; 1.4 keeps the lookup roughly isotropic in grid spacing.
LAT_LOOKUP_SCALE = 1.4
# High-pass scale for --field fine, in degrees. 0.6 deg sits just below what the
# O320 driving input can resolve, so the fully-transmitted part of the filtered
# field is what the model had to invent rather than inherit. The Gaussian
# rolloff also passes half the amplitude at 1.6 deg, which the driver DOES
# carry; that leakage is inherited correctly by both truth and model, so it
# biases a truth-versus-model contrast towards agreement, never away from it.
DEFAULT_FINE_CUT_DEG = 0.6
# Smallest map drawn, in degrees of latitude, when --min-span is given. Default 0:
# the requested box is drawn as it is (owner, 23 Nov 2026: "i dont want necessarily
# 12 degrees minimum please remove this enforcement"). The smooth (Gouraud) drawing
# shows no grid cells at any zoom; only --cells shows them.
MIN_SPAN_DEG = 0.0
# Triangles longer than this multiple of the median edge bridge a gap in the
# source points (for example the edge of a local domain) and are not drawn.
MAX_EDGE_RATIO = 6.0

def default_titles(lres: str = "O320", hres: str = "O1280") -> dict[str, str]:
    """Preset panel titles; lres / hres name the input and output grids (O320 -> O1280 by default)."""
    return {
        "eefo": f"Input (EEFO {lres})",
        "enfo": f"Truth (operational ENFO {hres}, same member number)",
        "control": f"Model, control arm ({hres})",
        "guided": f"Model, guided arm ({hres})",
    }


DEFAULT_TITLES = default_titles()


def default_title(key: str, hres: str = "O1280") -> str:
    """Panel title for a source key without an explicit --title."""
    if key.lower() == "model":
        return f"Model ({hres})"
    return default_titles(hres=hres).get(key, f"Model, {key} ({hres})")



def input_res(lat) -> float:
    """Drawing resolution of the input panel, from the spacing of its own latitude rows.

    An O320 input (rows 0.28 deg apart) keeps the nearest-neighbour mesh that shows its
    coarse cells. A finer input (O1280 on the 9 km -> 4 km lane, rows 0.07 deg apart) is
    drawn on its native points like the output panels: rasterising it at 0.28 deg kept
    one point in sixteen and made a 9 km field look like a 31 km one.
    """
    rows = np.unique(np.round(np.asarray(lat, dtype=float), 4))
    if rows.size < 2:
        return DEFAULT_LRES_RES
    step = float(np.median(np.diff(rows)))
    return DEFAULT_HRES_RES if step < 0.5 * DEFAULT_LRES_RES else DEFAULT_LRES_RES


def octahedral_name(n_points: int) -> str | None:
    """'O<N>' when n_points is the size of a global octahedral grid (4 N (N + 9) points), else None
    (a regional file, for example the E2 box, does not tell its grid by its size)."""
    root = int(round((81 + int(n_points)) ** 0.5))
    if root * root != 81 + int(n_points) or (root - 9) % 2:
        return None
    n = (root - 9) // 2
    return f"O{n}" if n > 0 and 4 * n * (n + 9) == int(n_points) else None


# project names of the octahedral grids (lane names: 36 -> 9 km, 9 -> 4.4 km)
GRID_KM = {320: "36 km", 640: "18 km", 1280: "9 km", 2560: "4.4 km"}


def grid_from_lats(lat) -> str | None:
    """Octahedral grid of a regional file from its latitude rows: O_N rows are about 90/N degrees apart,
    snapped to the grids of the project (O320, O640, O1280, O2560); None when it cannot tell."""
    if lat is None:
        return None
    rows = np.unique(np.round(np.asarray(lat, dtype=np.float64), 4))
    if rows.size < 3:
        return None
    n = 90.0 / float(np.median(np.diff(rows)))
    best = min(GRID_KM, key=lambda k: abs(np.log(n / k)))
    return f"O{best}" if abs(np.log(n / best)) < 0.25 else None


def grid_label(name: str) -> str:
    """'O2560' -> 'O2560, 4.4 km' (the km of the project's grids), else the name."""
    km = GRID_KM.get(int(name[1:])) if name[:1] == "O" and name[1:].isdigit() else None
    return f"{name}, {km}" if km else name


def panel_titles(user_titles: dict[str, str], n_lres: int, n_hres: int, lat_lres=None,
                 lat_hres=None) -> tuple[dict[str, str], str]:
    """Titles of the panels and the output grid name. The grid names come from the file's point
    counts when the file is global, else from its latitude rows (a regional box), else the
    O320 -> O1280 defaults; '{lres}' and '{hres}' in a --title are replaced by them (with the km)."""
    lres = octahedral_name(n_lres) or grid_from_lats(lat_lres) or "O320"
    hres = octahedral_name(n_hres) or grid_from_lats(lat_hres) or "O1280"
    user = {k: v.replace("{lres}", grid_label(lres)).replace("{hres}", grid_label(hres))
            for k, v in user_titles.items()}
    return {**default_titles(lres, hres), **user}, hres

# Renderable fields. Each entry fixes the source weather states, the filename
# token and the fixed colour scale, so adding a field is a table entry rather
# than a new code path. Names, display units, the native-to-display conversion
# and the field colour maps come from eval.plotting.variables (``_with_house``
# below): msl in hPa, z_500 in dam, temperatures in K, wind in m s-1. The fixed
# colour ranges are given in those display units. "wind10m" keeps the original
# token and 0-25 m s-1 scale.
_VARIABLE_KEYS = {"wind10m": "10ff", "msl": "msl", "2t": "2t", "t_850": "t_850", "z_500": "z_500", "tp": "tp"}

VARIABLES: dict[str, dict] = {
    "wind10m": {
        "states": ("10u", "10v"),
        "combine": "hypot",
        "token": "10mwind",
        "vmin": 0.0,
        "vmax": DEFAULT_VMAX,
        "extend": "max",
        "fine_vmax": 2.5,
    },
    "msl": {
        "states": ("msl",),
        "combine": "single",
        "token": "msl",
        "vmin": 960.0,
        "vmax": 1040.0,
        "extend": "both",
        "fine_vmax": 0.8,
    },
    "2t": {
        "states": ("2t",),
        "combine": "single",
        "token": "2t",
        # The bulk of the field over these regions sits between about 260 and
        # 305 K (-13 to +32 degC); the ends saturate over ice sheets and desert,
        # which is why extend is "both". Symmetric about 273.15 K (-30..+30 degC)
        # so that the white middle of the house map (vik) sits at 0 degC.
        "vmin": 243.15,
        "vmax": 303.15,
        "extend": "both",
        "fine_vmax": 3.0,
    },
    "t_850": {
        "states": ("t_850",),
        "combine": "single",
        "token": "t850",
        # Observed span over the Europe cutout / wide North Atlantic in late
        # September 2025 is about 263-302 K (-10 to +29 degC); both ends extend.
        "vmin": 263.15,
        "vmax": 303.15,
        "extend": "both",
        "fine_vmax": 1.2,
    },
    "z_500": {
        "states": ("z_500",),
        "combine": "single",
        "token": "z500",
        # Observed span over the same regions and season is about 523-592 dam.
        "vmin": 522.0,
        "vmax": 592.0,
        "extend": "both",
        "fine_vmax": 0.3,
    },
    "tp": {
        # Total precipitation of the file's accumulation window (6 h at o2560, 12 h at o1280), in mm.
        # 0-30 mm keeps intense cells readable; heavier values saturate (extend max). The house rain
        # map (cmocean rain, rule 25) is white at zero, so dry ground stays white.
        "states": ("tp",),
        "combine": "single",
        "token": "tp",
        "vmin": 0.0,
        "vmax": 30.0,
        "extend": "max",
        "fine_vmax": 5.0,
    },
}


def _with_house(name: str, spec: dict) -> dict:
    """Fill name, unit, conversion and colour map of a VARIABLES entry from the house table."""
    from eval.plotting.variables import variable_spec

    house = variable_spec(_VARIABLE_KEYS[name])
    scale, offset = house.scale_offset
    return {
        **spec,
        "scale": scale,
        "offset": offset,
        "cmap": house.cmap,
        "subtitle": house.name,
        "cbar_label": house.label,
        "house_key": house.key,
    }


VARIABLES = {name: _with_house(name, spec) for name, spec in VARIABLES.items()}


def resolve_scale(args: argparse.Namespace) -> tuple[dict, float, float]:
    """(spec, vmin, vmax) for the requested variable, honouring explicit overrides."""
    spec = VARIABLES[args.variable]
    if getattr(args, "field", "value") == "fine":
        # The high-pass field is a departure from a local mean, so it is
        # centred on zero and needs a symmetric diverging scale.
        half = spec["fine_vmax"] if args.vmax is None else args.vmax
        return spec, -half, half
    vmin = spec["vmin"] if args.vmin is None else args.vmin
    vmax = spec["vmax"] if args.vmax is None else args.vmax
    return spec, vmin, vmax


def build_arg_parser(add_help: bool = True) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zoom_maps",
        add_help=add_help,
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--run", action="append", default=[], metavar="KEY=DIR",
        help="Prediction arm: KEY=<predictions dir>. Repeatable; the first run also provides the eefo/enfo panels.",
    )
    p.add_argument(
        "--grib", action="append", default=[], metavar="KEY=FILE",
        help="Extra panel from a single-member GRIB file holding 10u/10v (e.g. step-0 fields from FDB/MARS). Repeatable.",
    )
    p.add_argument(
        "--title", action="append", default=[], metavar="KEY=TITLE",
        help="Override the first title line for a panel key (defaults: eefo/enfo/control/guided presets, else "
             "KEY with the output grid, read from a global file's size, else O1280). '{lres}' / '{hres}' in "
             "TITLE become the input / output grid names.",
    )
    p.add_argument("--trajectory-npz", action="append", default=[], metavar="KEY=FILE",
                   help="Opt-in saved seeding_fields.npz comparison; repeat for three models, with target from the first.")
    p.add_argument("--rotation-instrument", default=None, help="Path to tc_rotation.py for saved-NPZ panels.")
    p.add_argument("--seed", type=int, default=1000, help="Saved free-sample seed for --trajectory-npz.")
    p.add_argument("--storm-half-width-km", type=float, default=350, help="Saved-NPZ panel half width.")
    p.add_argument("--band-vmax", type=float, default=6, help="Symmetric wind-speed band colour limit in m/s.")
    p.add_argument("--date", required=True, help="Init date YYYYMMDD.")
    p.add_argument("--step", type=int, required=True, help="Lead time in hours (predictions file suffix for --run panels).")
    p.add_argument("--member", type=int, default=1, help="Ensemble member number (selects within --run files; label-only for --grib panels, which are already single-member).")
    p.add_argument(
        "--members", default=None, metavar="SPEC",
        help="Render every listed member as one multi-panel figure per source instead of "
             "one figure for a single member. SPEC is 'all', a range like '1-10', or a "
             "comma-separated list like '1,3,5'. --member is then only the label used when "
             "a --grib panel carries no member axis.",
    )
    p.add_argument(
        "--grid-cols", type=int, default=5,
        help="Columns in the member grid produced by --members (default: 5).",
    )
    p.add_argument("--output-dir", required=True, help="Directory for the PNGs and manifest.")
    p.add_argument("--no-input", action="store_true", default=False, help="Skip the eefo (input) panel.")
    p.add_argument("--min-span", type=float, default=MIN_SPAN_DEG,
                   help="Optional smallest map span in degrees of latitude: a smaller --extent is widened "
                        "to it around its centre. Default 0: the box is drawn exactly as requested.")
    p.add_argument("--dpi", type=int, default=RENDER_DPI,
                   help=f"PNG resolution (default {RENDER_DPI}); 300 doubles the pixels of every panel.")
    p.add_argument("--cells", action="store_true", default=False,
                   help="Real resolution: draw every panel as its own grid cells (nearest neighbour on a fine "
                        "raster) instead of blending between grid points, so a 9 km input shows 9 km cells "
                        "beside 4 km cells of the target and the model.")
    p.add_argument("--no-truth", action="store_true", default=False, help="Skip the enfo (embedded truth) panel.")
    p.add_argument("--extent", nargs=4, type=float, default=list(DEFAULT_EXTENT), metavar=("LONMIN", "LONMAX", "LATMIN", "LATMAX"), help=f"Map extent (default: {DEFAULT_EXTENT}).")
    p.add_argument("--variable", choices=sorted(VARIABLES), default="wind10m",
                   help="Field to render (default: wind10m, the 10 m wind speed).")
    p.add_argument("--vmin", type=float, default=None, help="Colour-scale minimum in display units (hPa, K, dam, m/s; default: the variable's own).")
    p.add_argument("--vmax", type=float, default=None, help=f"Colour-scale maximum in display units (default: the variable's own; {DEFAULT_VMAX} m/s for wind10m).")
    p.add_argument(
        "--field", choices=("value", "fine"), default="value",
        help="value (default): the field itself. fine: a high-pass keeping the scales at and "
             "below --fine-cut-deg, i.e. the detail the O320 input could not carry, on a "
             "symmetric diverging scale.",
    )
    p.add_argument(
        "--fine-cut-deg", type=float, default=DEFAULT_FINE_CUT_DEG,
        help="High-pass scale in degrees for --field fine (default: "
             f"{DEFAULT_FINE_CUT_DEG}). Gaussian rolloff, not a brick wall: it transmits 99%% "
             "at this wavelength and 50%% at 2.67x it.",
    )
    p.add_argument("--region-tag", default="europe-cutout", help="Region tag used in output filenames (default: europe-cutout).")
    p.add_argument("--time", default="0000", help="Init time HHMM (default: 0000).")
    p.add_argument("--proj-lon", type=float, default=None, help="Lambert conformal central longitude (default: the centre of --extent). Ignored when the extent crosses the dateline (plate carree is used).")
    p.add_argument("--proj-lat", type=float, default=None, help="Lambert conformal central latitude (default: the centre of --extent).")
    from .scale_maps import add_layout_args
    add_layout_args(p)
    return p


def _parse_kv(specs: list[str], what: str) -> dict[str, str]:
    """Parse repeated KEY=VALUE options, preserving order."""
    out: dict[str, str] = {}
    for spec in specs:
        key, sep, value = spec.partition("=")
        if not sep or not key or not value:
            raise SystemExit(f"Bad --{what} spec {spec!r}: expected KEY=VALUE.")
        out[key] = value
    return out


def nearest_grid(
    lat: np.ndarray,
    lon: np.ndarray,
    val: np.ndarray,
    *,
    extent: tuple[float, float, float, float],
    margin: float = DEFAULT_MARGIN,
    res: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest-neighbour resampling of unstructured points to a regular lon/lat grid.

    Returns (grid_lons, grid_lats, grid_values); the grid covers extent+margin
    so a conic projection's corners stay filled.
    """
    from scipy.spatial import cKDTree

    lon = np.where(lon > 180.0, lon - 360.0, lon)
    m = ((lon >= extent[0] - margin) & (lon <= extent[1] + margin)
         & (lat >= extent[2] - margin) & (lat <= extent[3] + margin))
    if not np.any(m):
        raise ValueError("No source points fall inside the requested extent.")
    tree = cKDTree(np.column_stack([lon[m], lat[m] * LAT_LOOKUP_SCALE]))
    gx = np.arange(extent[0] - margin, extent[1] + margin, res)
    gy = np.arange(extent[2] - margin, extent[3] + margin, res)
    grid_x, grid_y = np.meshgrid(gx, gy)
    _, idx = tree.query(np.column_stack([grid_x.ravel(), grid_y.ravel() * LAT_LOOKUP_SCALE]), workers=-1)
    return gx, gy, val[m][idx].reshape(grid_y.shape)


def widen_extent(
    extent: tuple[float, float, float, float], min_span_deg: float = MIN_SPAN_DEG,
) -> tuple[float, float, float, float]:
    """(lon_min, lon_max, lat_min, lat_max) widened around its centre to the minimum span.

    Both spans are measured in degrees of latitude, so the longitude span becomes at
    least ``min_span_deg / cos(central latitude)``. A box that is large enough, or one
    that crosses the dateline (lon_min > lon_max), is returned unchanged.
    """
    lon_min, lon_max, lat_min, lat_max = (float(v) for v in extent)
    if lon_min > lon_max or not min_span_deg or min_span_deg <= 0:
        return (lon_min, lon_max, lat_min, lat_max)
    lat_c = 0.5 * (lat_min + lat_max)
    lat_half = max(0.5 * (lat_max - lat_min), 0.5 * min_span_deg)
    coslat = max(np.cos(np.radians(lat_c)), 0.1)
    lon_c = 0.5 * (lon_min + lon_max)
    lon_half = max(0.5 * (lon_max - lon_min), 0.5 * min_span_deg / coslat)
    widened = (
        round(lon_c - lon_half, 2), round(lon_c + lon_half, 2),
        round(max(lat_c - lat_half, -90.0), 2), round(min(lat_c + lat_half, 90.0), 2),
    )
    if (lon_max - lon_min) >= 2 * lon_half - 1e-9 and (lat_max - lat_min) >= 2 * lat_half - 1e-9:
        return (lon_min, lon_max, lat_min, lat_max)
    return widened


def _span_text(lo: float, hi: float, positive: str, negative: str) -> str:
    """"40.0–52.0°N" when both ends share a hemisphere, else "5.0°W–10.0°E"."""
    def word(v: float) -> tuple[str, str]:
        return f"{abs(v):.1f}", positive if v >= 0 else negative

    (a, ha), (b, hb) = word(lo), word(hi)
    return f"{a}–{b}°{ha}" if ha == hb else f"{a}°{ha}–{b}°{hb}"


def box_text(extent: tuple[float, float, float, float]) -> str:
    """The longitude and latitude span of a map box, e.g. "76.0–64.0°W, 22.0–34.0°N"."""
    lon_min, lon_max = (((float(v) + 180.0) % 360.0) - 180.0 for v in extent[:2])
    return (f"{_span_text(lon_min, lon_max, 'E', 'W')}, "
            f"{_span_text(float(extent[2]), float(extent[3]), 'N', 'S')}")


def resolve_extent(args: argparse.Namespace) -> tuple[tuple[float, float, float, float], str]:
    """(extent drawn, title line) for the requested --extent, printing what is used.

    The requested box is drawn as given, unless --min-span asks to widen a smaller one. The
    projection centre defaults to the centre of the box drawn, so a box far from
    Europe is not drawn on a cone centred on Europe.
    """
    requested = tuple(float(v) for v in args.extent)
    min_span = float(getattr(args, "min_span", None) or 0.0)
    extent = widen_extent(requested, min_span)
    line = f"map box {box_text(extent)}"
    if extent != requested:
        line += f" (widened from {box_text(requested)})"
        print(f"warning: the requested map box {box_text(requested)} is smaller than the "
              f"{min_span:g}-degree minimum (--min-span); drawing {box_text(extent)}", flush=True)
    if list(requested) == list(DEFAULT_EXTENT):
        print("note: no --extent given, so the default Europe box is drawn", flush=True)
    print(f"extent used: {line}", flush=True)
    if getattr(args, "proj_lon", None) is None:
        args.proj_lon = 0.5 * (extent[0] + extent[1])
    if getattr(args, "proj_lat", None) is None:
        args.proj_lat = 0.5 * (extent[2] + extent[3])
    return extent, line


def highpass_at_points(
    lat: np.ndarray,
    lon: np.ndarray,
    val: np.ndarray,
    *,
    extent: tuple[float, float, float, float],
    res: float,
    fine_cut_deg: float,
    margin: float = DEFAULT_MARGIN,
) -> np.ndarray:
    """The --field fine high-pass of unstructured values, evaluated at the source points.

    The low-pass is the Gaussian smooth of the nearest-neighbour regular grid
    (spacing ``res``, sigma half of ``fine_cut_deg``) that the regular-grid view
    uses. It is interpolated bilinearly back to the source points, which is
    accurate because it is smooth on the grid spacing, and subtracted there. The
    grid-scale detail of the result is therefore the source's own, point by point;
    nothing smooths it. Points outside the grid get NaN.
    """
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    gx, gy, grid = nearest_grid(lat, lon, val, extent=extent, margin=margin, res=res)
    low = gaussian_filter(grid, fine_cut_deg / res / 2.0, mode="nearest")
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    lookup = RegularGridInterpolator((gy, gx), low, bounds_error=False, fill_value=np.nan)
    return val - lookup(np.column_stack([lat, lon]))


def native_triangulation(
    ax,
    lat: np.ndarray,
    lon: np.ndarray,
    values: list[np.ndarray],
    *,
    extent: tuple[float, float, float, float],
    field: str,
    fine_cut_deg: float,
    res: float,
    margin: float = DEFAULT_MARGIN,
):
    """(triangulation, [values]) of the native points that cover the map of ``ax``.

    The points are projected into the map's own coordinates and triangulated
    there, so ``ax.tripcolor(..., shading="gouraud")`` draws each value at its own
    grid point and blends linearly between neighbours. Call after the axes extent
    is set; points more than 3 % outside the view are dropped.
    """
    import cartopy.crs as ccrs
    from matplotlib.tri import Triangulation

    lon = np.where(lon > 180.0, lon - 360.0, lon)
    m = ((lon >= extent[0] - margin) & (lon <= extent[1] + margin)
         & (lat >= extent[2] - margin) & (lat <= extent[3] + margin))
    if not np.any(m):
        raise ValueError("No source points fall inside the requested extent.")
    lat_m, lon_m = lat[m], lon[m]
    vals = [np.asarray(v, dtype=np.float64)[m] for v in values]
    if field == "fine":
        vals = [highpass_at_points(lat_m, lon_m, v, extent=extent, res=res,
                                   fine_cut_deg=fine_cut_deg, margin=margin) for v in vals]
    xy = ax.projection.transform_points(ccrs.PlateCarree(), lon_m, lat_m)
    x, y = xy[:, 0], xy[:, 1]
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    # pad by at least three point spacings, so a close-up of a coarse field reaches the map corners
    deg = 1.0 if isinstance(ax.projection, ccrs.PlateCarree) else 111_320.0
    px, py = max(0.03 * (x1 - x0), 3 * res * deg), max(0.03 * (y1 - y0), 3 * res * deg)
    keep = (np.isfinite(x) & np.isfinite(y)
            & (x >= x0 - px) & (x <= x1 + px) & (y >= y0 - py) & (y <= y1 + py))
    for v in vals:
        keep &= np.isfinite(v)
    if keep.sum() < 3:
        raise ValueError("Fewer than three source points fall inside the map.")
    tri = Triangulation(x[keep], y[keep])
    tx, ty = tri.x[tri.triangles], tri.y[tri.triangles]
    longest = np.hypot(tx - np.roll(tx, 1, axis=1), ty - np.roll(ty, 1, axis=1)).max(axis=1)
    tri.set_mask(longest > MAX_EDGE_RATIO * np.median(longest))
    return tri, [v[keep] for v in vals]


# A map that holds few source points (a close-up, or a coarse input on a small box) shows the straight-edged
# facets of linear (Gouraud) shading. Such a triangulation is refined 8x8 with a cubic interpolant first, so the
# panel stays smooth (owner 23 Nov: "i want it to be beautiful"); a dense map is drawn as before.
SMOOTH_REFINE_MAX_POINTS = 40_000
SMOOTH_REFINE_SUBDIV = 3


def smooth_refine(tri, vals) -> list[tuple]:
    """[("tri", refined triangulation, refined values)] by a C1 cubic interpolation of each value array."""
    from matplotlib.tri import CubicTriInterpolator, UniformTriRefiner

    refiner = UniformTriRefiner(tri)
    out = []
    for v in vals:
        interp = CubicTriInterpolator(tri, v, kind="geom")
        t2, v2 = refiner.refine_field(v, triinterpolator=interp, subdiv=SMOOTH_REFINE_SUBDIV)
        # the cubic interpolant overshoots on long or thin triangles (page 03 input printed "max 7e13 m/s",
        # 23 Nov): the refined field never leaves the range of its own native values
        v = np.asarray(v, dtype=np.float64)
        lo, hi = (np.nanmin(v), np.nanmax(v)) if np.isfinite(v).any() else (np.nan, np.nan)
        out.append(("tri", t2, np.clip(np.asarray(v2, dtype=np.float64), lo, hi)))
    return out


def cells_res(extent) -> float:
    """Raster step of the --cells drawing: fine enough that every source grid point
    (4 km apart at O2560) shows as its own cell, capped at about 4000 columns."""
    return max(0.01, (float(extent[1]) - float(extent[0]) + 2 * DEFAULT_MARGIN) / 4000.0)


def _source_layers(
    ax, *, lat, lon, values, res, extent, field, fine_cut_deg, cells=False,
) -> list[tuple]:
    """What to draw for one source, one layer per value array.

    Native O1280 sources (``res`` below the O320 one) become a triangulation of
    their own points, drawn with Gouraud shading: no grid-cell blocks at any zoom.
    The O320 input stays a nearest-neighbour mesh on purpose, so its coarse cells
    remain visible.
    """
    if cells:
        # Real resolution: every source is resampled nearest-neighbour onto one fine
        # raster, so each grid point is drawn as its own cell (9 km cells for an O1280
        # input, 4 km cells for an O2560 field) and nothing is blended between points.
        res = cells_res(extent)
    elif res < DEFAULT_LRES_RES:
        tri, vals = native_triangulation(ax, lat, lon, values, extent=extent, field=field,
                                         fine_cut_deg=fine_cut_deg, res=res)
        if tri.x.size <= SMOOTH_REFINE_MAX_POINTS:
            return smooth_refine(tri, vals)
        return [("tri", tri, v) for v in vals]
    layers = []
    for val in values:
        gx, gy, grid = nearest_grid(lat, lon, val, extent=extent, res=res)
        if field == "fine":
            from scipy.ndimage import gaussian_filter
            # Subtract a Gaussian smooth of the regridded field: a high-pass built as
            # identity minus low-pass, in real space, with no transform involved. sigma
            # is half --fine-cut-deg, which makes the high-pass transmit 99% at a
            # wavelength of fine_cut_deg and 50% at 2.67x it. The rolloff is gradual, so
            # the panel is not a sharp band.
            grid = grid - gaussian_filter(grid, fine_cut_deg / res / 2.0, mode="nearest")
        layers.append(("mesh", (gx, gy), grid))
    return layers


def _layer_inside(ax, layer: tuple, bounds) -> np.ndarray:
    """For each value of a drawn layer, whether its point lies inside ``bounds`` (``inner_bounds``)."""
    kind, geometry, data = layer
    if bounds is None:
        return np.ones(np.shape(data), dtype=bool)
    if kind == "tri":
        import cartopy.crs as ccrs

        ll = ccrs.PlateCarree().transform_points(ax.projection, np.asarray(geometry.x), np.asarray(geometry.y))
        return inside_bounds(bounds, ll[:, 1], ll[:, 0])
    gx, gy = geometry
    gx, gy = np.broadcast_arrays(*np.meshgrid(gx, gy)) if np.ndim(gx) == 1 else (gx, gy)
    return inside_bounds(bounds, gy, gx)


def _gouraud_mesh(ax, tri, data, *, cmap, vmin: float, vmax: float):
    """``ax.tripcolor(tri, data, shading="gouraud", rasterized=True)`` without the data-limit pass.

    matplotlib before 3.11 adds the mesh with ``autolim=True``, which builds one Path object per triangle only to
    find the data limits: 300 of the 980 s of a profiled suite (Atos job 30015063, 30 calls, 19.8 million paths).
    The limits are the corners of the triangulation, as matplotlib 3.11 itself now sets them; the pixels are the same.
    """
    from matplotlib.collections import TriMesh

    values = np.asarray(data)
    if values.shape != tri.x.shape:
        raise ValueError(f"gouraud mesh needs one value per point: {values.shape} values, {tri.x.shape} points")
    mesh = TriMesh(tri, alpha=1.0, array=values, cmap=cmap, rasterized=True)   # alpha 1.0 as tripcolor passes it
    mesh.set_clim(vmin, vmax)
    mesh.autoscale_None()
    ax.grid(False)
    ax.update_datalim(((tri.x.min(), tri.y.min()), (tri.x.max(), tri.y.max())))
    ax.autoscale_view()
    ax.add_collection(mesh, autolim=False)
    return mesh


def _draw_layer(ax, layer: tuple, *, cmap, vmin: float, vmax: float):
    import cartopy.crs as ccrs

    kind, geometry, data = layer
    if kind == "tri":
        return _gouraud_mesh(ax, geometry, data, cmap=cmap, vmin=vmin, vmax=vmax)
    gx, gy = geometry
    return ax.pcolormesh(gx, gy, data, transform=ccrs.PlateCarree(), cmap=cmap,
                         vmin=vmin, vmax=vmax, shading="auto", rasterized=True)


def is_single_field(da) -> bool:
    """True when a target has one field for every member: no member axis, or the same values in the first two
    members (a deterministic analysis such as iekm, copied into each member slot). Its title names no member."""
    d = da.isel(sample=0) if "sample" in da.dims else da
    if "ensemble_member" not in d.dims or d.sizes["ensemble_member"] < 2:
        return True
    if "weather_state" in d.dims:
        d = d.isel(weather_state=0)
    a = np.asarray(d.isel(ensemble_member=0).values)
    b = np.asarray(d.isel(ensemble_member=1).values)
    return bool(np.array_equal(a, b, equal_nan=True))


def input_source(ds, warn: bool = True):
    """Where the input panel comes from: ``(variable, lat, lon, note)`` or ``None`` when the file has no input.

    Newer files carry the native input ``x`` on ``lat_lres``/``lon_lres``. Older or lean files carry only
    ``x_interp`` on the output grid: the panel is then drawn from it and its title says so, instead of the whole
    command failing with "No variable named 'lat_lres'" (seen in judge and suite reads, docs 3-26 Nov 2026).
    """
    if "x" in ds and "lat_lres" in ds and "lon_lres" in ds:
        return "x", ds["lat_lres"].values, ds["lon_lres"].values, ""
    log = logging.getLogger(__name__).warning if warn else (lambda *a: None)
    for name in ("x_interp_members", "x_interp"):   # each member its own input where the file has them
        if name in ds:
            log("zoom_maps: no native input (x on lat_lres) in the file; the input panel is drawn from %s, "
                                                "the input interpolated to the output grid.", name)
            return name, ds["lat_hres"].values, ds["lon_hres"].values, " [interpolated to the output grid]"
    log("zoom_maps: the file carries no input (x or x_interp); the input panel is left out.")
    return None


def pick_input_member(d, member: int):
    """One slice of an ``input_member`` axis (an interpolated input kept per input member), else ``d`` unchanged.

    With a coordinate, the slice labelled ``member``. Without one, the axis is positional and the files this
    repository writes number their members from 1, so member m is position m - 1. A size-1 axis, or a member
    outside the axis, gives the first slice.
    """
    if "input_member" not in d.dims:
        return d
    n = d.sizes["input_member"]
    if "input_member" in d.coords:
        labels = [int(v) for v in np.asarray(d["input_member"].values).reshape(-1)]
        return d.isel(input_member=labels.index(member) if member in labels else 0)
    return d.isel(input_member=member - 1 if 1 <= member <= n else 0)


def _member_slice(da, member: int) -> np.ndarray:
    """Select one member as (grid_point, weather_state), matching the spectra proxy convention."""
    d = da.isel(sample=0) if "sample" in da.dims else da
    if "ensemble_member" in d.dims:
        d = d.sel(ensemble_member=member)
    d = pick_input_member(d, member)
    arr = np.asarray(d.values, dtype=np.float64)
    if d.dims and d.dims[0] == "weather_state" and arr.ndim == 2:
        arr = arr.T
    return arr


def _combine(cols: list[np.ndarray], spec: dict) -> np.ndarray:
    """Reduce the spec's source states to one field, in the spec's own units."""
    val = np.hypot(cols[0], cols[1]) if spec["combine"] == "hypot" else cols[0]
    return val * spec["scale"] + spec["offset"]


def _field(arr: np.ndarray, states: list[str], spec: dict) -> np.ndarray:
    """Extract one renderable field from a (grid_point, weather_state) array."""
    missing = [s for s in spec["states"] if s not in states]
    if missing:
        raise SystemExit(
            f"Prediction file has no weather state(s) {missing}; it carries {states}."
        )
    return _combine([arr[:, states.index(s)] for s in spec["states"]], spec)


def read_grib_field(path: str | Path, spec: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lat, lon, field) from a GRIB file holding the spec's states for one member."""
    import earthkit.data as ekd

    wanted = set(spec["states"])
    comp: dict[str, np.ndarray] = {}
    lat = lon = None
    for field in ekd.from_source("file", str(path)):
        short_name = field.metadata().get("shortName")
        if short_name in wanted:
            ll = field.to_latlon()
            comp[short_name] = np.asarray(field.to_numpy(), dtype=np.float64).reshape(-1)
            lat = np.asarray(ll["lat"], dtype=np.float64).reshape(-1)
            lon = np.asarray(ll["lon"], dtype=np.float64).reshape(-1)
    missing = wanted - set(comp)
    if missing:
        raise SystemExit(f"{path}: GRIB file is missing {sorted(missing)}.")
    return lat, lon, _combine([comp[s] for s in spec["states"]], spec)


def _projection(extent, proj_lon: float, proj_lat: float):
    """Shared projection rule; an explicit --proj-lon/--proj-lat recentres the Lambert cone."""
    import cartopy.crs as ccrs
    from eval.plotting.maps_helpers import lambert_for, region_projection

    proj = region_projection(*extent)
    if isinstance(proj, ccrs.PlateCarree):
        return proj
    return lambert_for(proj_lon, proj_lat)


def _style_for(spec: dict, field: str):
    """(colour map, colour-bar label) for a value or a fine-scale (high-pass) panel."""
    from eval.plotting import variable_spec

    house = variable_spec(spec["house_key"])
    if field == "fine":
        # The high-pass field is a departure from a local mean: zero-centred, RdBu_r.
        return "RdBu_r", f"{house.name}, fine-scale part ({house.unit})"
    return house.field_cmap(), spec["cbar_label"]


def _fine_note(field: str, fine_cut_deg: float) -> str:
    # State the real filter response, not just the parameter: the high-pass passes
    # 99% at fine_cut_deg and 50% at 2.67x it (Gaussian rolloff, not a brick wall).
    if field != "fine":
        return ""
    return f", high-pass (full below {fine_cut_deg:g}°, half at {2.67 * fine_cut_deg:.1f}°)"


def _render(
    *,
    out_path: Path,
    title: str,
    member: int | None,
    date: str,
    time: str,
    step: int,
    lat: np.ndarray,
    lon: np.ndarray,
    val: np.ndarray,
    res: float,
    extent: tuple[float, float, float, float],
    spec: dict,
    vmin: float,
    vmax: float,
    proj_lon: float,
    proj_lat: float,
    field: str = "value",
    fine_cut_deg: float = DEFAULT_FINE_CUT_DEG,
    box_line: str = "",
    cells: bool = False,
) -> None:
    """One map panel, written as ``out_path`` (PNG, 150 dpi) plus a PDF sibling."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from eval.plotting import add_geography, eval_style, save_figure

    init_dt = datetime.strptime(date + time, "%Y%m%d%H%M")
    valid_dt = init_dt + timedelta(hours=step)
    cmap, cbar_label = _style_for(spec, field)

    with eval_style():
        fig = plt.figure(figsize=(11, 7.5))
        ax = fig.add_subplot(1, 1, 1, projection=_projection(extent, proj_lon, proj_lat))
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        (layer,) = _source_layers(ax, lat=lat, lon=lon, values=[val], res=res, extent=extent,
                                  field=field, fine_cut_deg=fine_cut_deg, cells=cells)
        mesh = _draw_layer(ax, layer, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_extent(extent, crs=ccrs.PlateCarree())  # drawing may have autoscaled the view
        add_geography(ax, coast_lw=0.9, label_size=8)
        ax.set_title(
            f"{title}\n{spec['subtitle']}{_fine_note(field, fine_cut_deg)}"
            f"{'' if member is None else f', member {member}'}\n"
            f"init {init_dt:%Y-%m-%d %H} UTC, lead time {step} h, valid {valid_dt:%Y-%m-%d %H} UTC"
            + (f"\n{box_line}" if box_line else ""),
            fontsize=12,
        )
        cbar = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.06, aspect=40, shrink=0.8,
                            extend=spec["extend"] if field == "value" else "both")
        cbar.set_label(cbar_label)
        save_figure(fig, out_path, close=True, dpi=_DPI[0])


def parse_members(spec: str, available: list[int]) -> list[int]:
    """Members named by a --members spec: 'all', '1-10', or '1,3,5'.

    Members the file does not carry are dropped with a warning rather than
    treated as an error, because arms of the same campaign do not always hold the
    same members: a member whose inference job failed leaves a gap, and a figure
    of the nine members that exist is more useful than no figure at all.
    """
    text = str(spec).strip().lower()
    if text in ("all", "*"):
        return list(available)
    wanted: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, _, hi = part.partition("-")
            wanted.extend(range(int(lo), int(hi) + 1))
        else:
            wanted.append(int(part))
    present = [m for m in wanted if m in available]
    missing = [m for m in wanted if m not in available]
    if missing:
        print(f"warning: members {missing} are not in this file (it carries "
              f"{available}); rendering {present}", flush=True)
    if not present:
        raise SystemExit(f"--members asks for {wanted}, none of which the file carries.")
    return present


def _render_grid(
    *,
    out_path: Path,
    title: str,
    members: list[int],
    values: list[np.ndarray],
    date: str,
    time: str,
    step: int,
    lat: np.ndarray,
    lon: np.ndarray,
    res: float,
    extent: tuple[float, float, float, float],
    spec: dict,
    vmin: float,
    vmax: float,
    proj_lon: float,
    proj_lat: float,
    ncols: int = 5,
    field: str = "value",
    fine_cut_deg: float = DEFAULT_FINE_CUT_DEG,
    box_line: str = "",
    cells: bool = False,
    scored_bounds=None,
) -> None:
    """One figure holding every member of a single source on a shared colour scale.

    ``scored_bounds`` (``eval.shared.edge_strip.inner_bounds`` of the output grid) limits the printed
    peaks to the points outside the box-edge strip of a regional grid; the maps still show the strip.

    The members are prepared and drawn exactly as the single-member renderer
    does, so a panel of this figure and the corresponding standalone PNG show
    the same field; only the layout differs.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from eval.plotting import add_geography, eval_style, save_figure, variable_spec

    init_dt = datetime.strptime(date + time, "%Y%m%d%H%M")
    valid_dt = init_dt + timedelta(hours=step)
    ncols = max(1, min(int(ncols), len(members)))   # one field (an analysis target) is one panel
    nrows = int(np.ceil(len(members) / float(ncols)))
    cmap, cbar_label = _style_for(spec, field)
    unit = variable_spec(spec["house_key"]).unit

    with eval_style():
        proj = _projection(extent, proj_lon, proj_lat)
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(3.5 * ncols, 3.6 * nrows),
            subplot_kw={"projection": proj}, squeeze=False,
        )
        axes = np.atleast_1d(axes).ravel()
        for ax in axes:
            ax.set_extent(extent, crs=ccrs.PlateCarree())
        # Every panel shares the projection and extent, so one set of layers
        # (one triangulation for a native source) serves all members.
        layers = _source_layers(axes[0], lat=lat, lon=lon, values=values, res=res,
                                extent=extent, field=field, fine_cut_deg=fine_cut_deg, cells=cells)
        mesh = None
        for i, (ax, member, layer) in enumerate(zip(axes, members, layers)):
            mesh = _draw_layer(ax, layer, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            grid = layer[2]
            gl = add_geography(ax, label_size=6.5)
            if gl is not None:
                gl.left_labels = i % ncols == 0
                gl.bottom_labels = i + ncols >= len(members)
            # the map shows the box-edge strip of a regional grid; the printed peak leaves it out
            scored = _layer_inside(ax, layer, scored_bounds)
            g = np.where(scored, np.asarray(grid, dtype=np.float64), np.nan)
            peak = (float(np.nanmax(g)) if field == "value" else float(np.nanmax(np.abs(g)))) \
                if np.isfinite(g).any() else float("nan")
            peak_word = "max" if field == "value" else "max |value|"
            ax.set_title(f"Member {member} ({peak_word} {peak:.1f} {unit})" if len(members) > 1
                         else f"{peak_word} {peak:.1f} {unit}", fontsize=9)
        for ax in axes[len(members):]:
            ax.set_visible(False)
        if mesh is not None:
            cbar = fig.colorbar(mesh, ax=axes.tolist(), orientation="horizontal",
                                pad=0.04, aspect=50, fraction=0.05,
                                extend=spec["extend"] if field == "value" else "both")
            cbar.set_label(cbar_label)
        # the title sits just above the drawn top of the first row of panels (map, labels and panel
        # title), not at a fixed fraction of a tall figure: no blank band under it
        renderer = fig.canvas.get_renderer()
        fig.canvas.draw()
        h_px = fig.get_size_inches()[1] * fig.dpi
        top = max(ax.get_tightbbox(renderer).y1 for ax in axes[:len(members)]) / h_px
        fig.suptitle(
            f"{title}\n{spec['subtitle']}{_fine_note(field, fine_cut_deg)}"
            f"{f', {len(members)} members' if len(members) > 1 else ''}\n"
            f"init {init_dt:%Y-%m-%d %H} UTC, lead time {step} h, valid {valid_dt:%Y-%m-%d %H} UTC"
            + (f"\n{box_line}" if box_line else ""),
            y=top + 0.08 / fig.get_size_inches()[1], va="bottom",
        )
        save_figure(fig, out_path, close=True, dpi=_DPI[0])


def run_member_grid(args: argparse.Namespace) -> int:
    """--members: one multi-panel figure per source, members side by side."""
    import xarray as xr

    runs = _parse_kv(args.run, "run")
    gribs = _parse_kv(args.grib, "grib")
    user_titles = _parse_kv(args.title, "title")
    titles, hres = panel_titles(user_titles, 0, 0)
    if not runs:
        raise SystemExit("--members needs at least one --run panel (GRIB files hold one member).")
    if gribs:
        raise SystemExit("--members and --grib cannot be combined: a GRIB panel has no member axis.")
    extent, box_line = resolve_extent(args)
    spec, vmin, vmax = resolve_scale(args)
    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    token = spec["token"] if args.field == "value" else f"{spec['token']}-fine"
    outputs: list[str] = []
    members: list[int] = []

    # (key, lat, lon, resolution, [member label], [field per member])
    panels: list[tuple[str, np.ndarray, np.ndarray, float, list[int], list[np.ndarray]]] = []
    for i, (key, run_dir) in enumerate(runs.items()):
        pred_file = Path(run_dir).expanduser() / f"predictions_{args.date}_step{args.step:03d}.nc"
        if not pred_file.exists():
            raise SystemExit(f"{pred_file} not found (run {key!r}).")
        ds = xr.open_dataset(pred_file, decode_timedelta=False)
        states = [str(s) for s in ds["weather_state"].values]
        lat_h, lon_h = ds["lat_hres"].values, ds["lon_hres"].values
        if i == 0:
            scored_bounds = inner_bounds(lat_h, lon_h)   # the output box minus its edge strip (None: global)
        available = [int(m) for m in np.asarray(ds["ensemble_member"].values).reshape(-1)]
        here = parse_members(args.members, available)
        if not members:
            members = here
        if i == 0:
            src = input_source(ds, warn=not args.no_input)
            lat_in = src[1] if src else lat_h
            titles, hres = panel_titles(user_titles, lat_in.size, lat_h.size, lat_in, lat_h)
            if src and not args.no_input:
                titles["eefo"] = titles["eefo"] + src[3]
                panels.append(("eefo", lat_in, src[2], input_res(lat_in), here,
                               [_field(_member_slice(ds[src[0]], m), states, spec) for m in here]))
            if not args.no_truth:
                # one analysis copied into every member slot (iekm) is drawn once, not ten times
                tm = here[:1] if is_single_field(ds["y"]) else here
                panels.append(("enfo", lat_h, lon_h, DEFAULT_HRES_RES, tm,
                               [_field(_member_slice(ds["y"], m), states, spec) for m in tm]))
        panels.append((key, lat_h, lon_h, DEFAULT_HRES_RES, here,
                       [_field(_member_slice(ds["y_pred"], m), states, spec) for m in here]))

    for key, lat, lon, res, member_labels, values in panels:
        out_path = out_dir / (
            f"{key}_{token}_init{args.date}_members{len(member_labels):02d}"
            f"_{args.region_tag}_f{args.step:03d}.png"
        )
        _render_grid(
            out_path=out_path, title=titles.get(key, default_title(key, hres)),
            members=member_labels, values=values, date=args.date, time=args.time,
            step=args.step,
            lat=lat, lon=lon, res=res, extent=extent, spec=spec, vmin=vmin, vmax=vmax,
            proj_lon=args.proj_lon, proj_lat=args.proj_lat, ncols=int(args.grid_cols),
            field=args.field, fine_cut_deg=args.fine_cut_deg, box_line=box_line,
            cells=bool(args.cells),
            scored_bounds=scored_bounds,
        )
        outputs.append(str(out_path))
        print(f"saved {out_path}", flush=True)

    write_manifest(out_root=out_dir, payload={
        "tool": "zoom_maps", "mode": "member_grid",
        "date": args.date, "time": args.time, "step": args.step, "members": members,
        "variable": args.variable, "field": args.field, "fine_cut_deg": args.fine_cut_deg,
        "runs": runs, "extent": list(extent), "extent_requested": list(args.extent),
        "vmin": vmin, "vmax": vmax,
        "outputs": outputs,
    }, filename=(
        f"zoom_maps_manifest_{token}_init{args.date}"
        f"_members{len(members):02d}_f{args.step:03d}.json"
    ))
    return 0


def run(args: argparse.Namespace) -> int:
    _DPI[0] = int(getattr(args, "dpi", None) or RENDER_DPI)
    if getattr(args, "trajectory_npz", None):
        from .plot_trajectory_wind_maps import run as trajectory_run
        return trajectory_run(args)

    layout = getattr(args, "layout", "panels")
    if layout != "panels":
        from .scale_maps import run_fronts, run_scales
        return run_scales(args) if layout == "scales" else run_fronts(args)

    import xarray as xr

    if getattr(args, "members", None):
        return run_member_grid(args)

    runs = _parse_kv(args.run, "run")
    gribs = _parse_kv(args.grib, "grib")
    user_titles = _parse_kv(args.title, "title")
    titles, hres = panel_titles(user_titles, 0, 0)
    if not runs and not gribs:
        raise SystemExit("Nothing to plot: give at least one --run or --grib panel.")
    extent, box_line = resolve_extent(args)
    spec, vmin, vmax = resolve_scale(args)
    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]] = []
    single_truth = False   # the target is one field for every member (no member in its title)
    for i, (key, run_dir) in enumerate(runs.items()):
        pred_file = Path(run_dir).expanduser() / f"predictions_{args.date}_step{args.step:03d}.nc"
        if not pred_file.exists():
            raise SystemExit(f"{pred_file} not found (run {key!r}).")
        ds = xr.open_dataset(pred_file, decode_timedelta=False)
        states = [str(s) for s in ds["weather_state"].values]
        lat_h, lon_h = ds["lat_hres"].values, ds["lon_hres"].values
        if i == 0:
            src = input_source(ds, warn=not args.no_input)
            lat_in = src[1] if src else lat_h
            titles, hres = panel_titles(user_titles, lat_in.size, lat_h.size, lat_in, lat_h)
            if src and not args.no_input:
                titles["eefo"] = titles["eefo"] + src[3]
                panels.append(("eefo", lat_in, src[2],
                               _field(_member_slice(ds[src[0]], args.member), states, spec),
                               input_res(lat_in)))
            if not args.no_truth:
                panels.append(("enfo", lat_h, lon_h,
                               _field(_member_slice(ds["y"], args.member), states, spec), DEFAULT_HRES_RES))
                single_truth = is_single_field(ds["y"])
        panels.append((key, lat_h, lon_h,
                       _field(_member_slice(ds["y_pred"], args.member), states, spec), DEFAULT_HRES_RES))
    for key, grib_path in gribs.items():
        lat, lon, val = read_grib_field(grib_path, spec)
        res = DEFAULT_HRES_RES if lat.size > 2_000_000 else DEFAULT_LRES_RES
        panels.append((key, lat, lon, val, res))

    outputs: list[str] = []
    # "fine" panels get their own filename token so the two field kinds never
    # overwrite each other in a shared output directory.
    token = spec["token"] if args.field == "value" else f"{spec['token']}-fine"
    for key, lat, lon, val, res in panels:
        out_path = out_dir / (
            f"{key}_{token}_init{args.date}_n{args.member:03d}"
            f"_{args.region_tag}_f{args.step:03d}.png"
        )
        _render(
            out_path=out_path, title=titles.get(key, default_title(key, hres)),
            member=None if key == "enfo" and single_truth else args.member,
            date=args.date, time=args.time, step=args.step,
            lat=lat, lon=lon, val=val, res=res, extent=extent, spec=spec,
            vmin=vmin, vmax=vmax,
            proj_lon=args.proj_lon, proj_lat=args.proj_lat,
            field=args.field, fine_cut_deg=args.fine_cut_deg, box_line=box_line,
            cells=bool(args.cells),
        )
        outputs.append(str(out_path))
        print(f"saved {out_path}", flush=True)

    write_manifest(out_root=out_dir, payload={
        "tool": "zoom_maps",
        "date": args.date, "time": args.time, "step": args.step, "member": args.member,
        "variable": args.variable,
        "field": args.field, "fine_cut_deg": args.fine_cut_deg,
        "runs": runs, "gribs": gribs, "extent": list(extent),
        "extent_requested": list(args.extent),
        "vmin": vmin, "vmax": vmax,
        "outputs": outputs,
    }, filename=(
        f"zoom_maps_manifest_{token}_init{args.date}"
        f"_n{args.member:03d}_f{args.step:03d}.json"
    ))
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
