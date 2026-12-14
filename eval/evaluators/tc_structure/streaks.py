"""Organisation of the 10 m wind texture around a cyclone centre (spiral bands and fine streaks).

Added 14 Dec 2026 after the owner saw a "rotation" in IFS wind-speed maps that the model lacks
(docs epics/fine-scale-o320-o1280/in-progress/support/20261214_tc_wind_rotation/README.md). The ring scores of
``core.py`` (asym_rmw, the profile) are azimuthal means or wavenumber 1 and cannot see how the texture is oriented;
these measures can. 9 km read of 14 Dec: 50-300 km bands equal to the 9 km ENS, fine streaks less aligned
(streak_arc 0.580 ENS vs 0.549 FS-242, 187 cases / 40 storms). ``measure_grid`` gives the numbers of that read's
``kit/wind_spiral.py`` to the last digit on the same local grid.

Method. The native points around the centre are linearly interpolated (Delaunay triangles) onto a ``dx_km``
local grid of +-``half_km`` (x east, y north, km; the southern hemisphere is mirrored so cyclonic =
counter-clockwise). On wind speed S:
  * the azimuthal-mean profile (10 km bins) is removed: the "ring anomaly";
  * band field = ring anomaly smoothed with a Gaussian of sigma 20 km (keeps wavelengths above ~100 km: the
    50-300 km wide spiral bands);
  * streak field = ring anomaly minus its smoothing with a Gaussian of sigma 40 km (keeps wavelengths below
    ~200 km; its gradients, hence ``streak_arc`` and ``streak_spiral_deg``, are dominated by the 20-40 km texture).
For each field, over 60-400 km from the centre:
  *_std_ms     standard deviation (m/s)
  *_arc        share of the gradient energy along the radius (0.5 = isotropic; > 0.5 = features aligned along rings)
  *_spiral_deg energy-weighted inward tilt of the features in the cyclonic sense (0 = circles or isotropic;
               synthetic 15 deg logarithmic spiral -> 14.8)
and the relative azimuthal Fourier amplitude of S on rings at 150-400 km for wavenumbers 6-16 (``an6_16_out``).

When the scores are missing (NaN), by design:
  * less than ``min_cover`` (0.98) of the 60-400 km annulus has data (storm near the edge of a regional file or
    in its box-edge strip): a partial annulus gives another number (on synthetic storms, half an annulus moved
    the band tilt from 8.2 to 5.6 deg and a missing 30 deg wedge from 12.1 to 11.2 deg), so it is not reported.
    Global files always hold the full annulus;
  * ``an6_16_out`` needs every ring from 150 to 400 km complete: it is a mean over rings and the amplitude
    grows with radius, so dropping rings changes it;
  * the native grid is coarser than ``max_spacing_km`` (20 km; e.g. O320): the texture is not resolved;
  * a field with no gradient at all gives NaN for *_arc and *_spiral_deg (not 0);
  * the runner leaves the INPUT row blank: it is held as nearest-neighbour blocks of the coarse grid (rule 41),
    and the block edges are what these scores would measure (synthetic 36 km blocks: streak_arc 0.69 for a
    field whose own value is 0.94).

The local grid is 9 km whatever the native grid. On a finer grid (4.4 km) the 9 km sampling folds the scales
below 18 km into the streak field: compare rows of the same native grid only.
"""
from __future__ import annotations

import math

import numpy as np

STREAK_COLS = ("band_std_ms", "band_arc", "band_spiral_deg",
               "streak_std_ms", "streak_arc", "streak_spiral_deg", "an6_16_out")
KM_PER_DEG = 111.2


def _nan_scores() -> dict:
    return {c: np.nan for c in STREAK_COLS}


def _grid(half_km, dx_km):
    g = np.arange(-half_km, half_km + dx_km / 2, dx_km)
    gx, gy = np.meshgrid(g, g)
    return gx, gy, np.hypot(gx, gy)


def _texture(F, m, gx, gy, rr, dx_km):
    fy, fx = np.gradient(F, dx_km)
    with np.errstate(invalid="ignore", divide="ignore"):
        ex, ey = gx / np.maximum(rr, 1e-6), gy / np.maximum(rr, 1e-6)
    gr = fx * ex + fy * ey
    e2 = fx ** 2 + fy ** 2
    a = m & (rr >= 60) & (rr <= 400)
    tot = float(np.sum(e2[a]))
    if not tot > 1e-12:                               # no gradient at all: no orientation to report
        return np.nan, np.nan
    arc = float(np.sum(gr[a] ** 2) / tot)
    tx, ty = -ey, ex                                  # counter-clockwise (cyclonic after mirroring)
    fxd, fyd = -fy, fx                                # feature direction = gradient rotated by 90 deg
    s = np.sign(fxd * tx + fyd * ty)
    s[s == 0] = 1
    fxd, fyd = fxd * s, fyd * s
    inward = -(fxd * ex + fyd * ey) / (np.sqrt(fxd ** 2 + fyd ** 2) + 1e-12)
    sp = float(np.degrees(np.arcsin(np.clip(np.sum(inward[a] * e2[a]) / tot, -1, 1))))
    return arc, sp


def measure_grid(U, V, *, dx_km: float = 9.0, half_km: float = 500.0, min_cover: float = 0.98) -> dict:
    """Measures on a local grid (U, V east/north m/s, NaN = no data), centre in the middle, northern-hemisphere
    orientation (mirror southern storms before calling). All NaN when less than ``min_cover`` of the 60-400 km
    annulus has data."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    gx, gy, rr = _grid(half_km, dx_km)
    S = np.hypot(U, V)
    m = np.isfinite(S) & (rr <= half_km - 2 * dx_km)
    out = _nan_scores()
    annulus = (rr >= 60) & (rr <= 400)
    ann = m & annulus
    if ann.sum() < min_cover * annulus.sum() or ann.sum() < 100:
        return out
    nb = int(half_km / 10) + 1
    b = np.minimum((rr / 10).astype(int), nb - 1)
    prof = np.bincount(b[m], weights=S[m], minlength=nb) / np.maximum(np.bincount(b[m], minlength=nb), 1)
    Fa = np.where(m, S - prof[b], 0.0)
    w = m.astype(float)
    band = np.where(m, gaussian_filter(Fa, 20 / dx_km) / np.maximum(gaussian_filter(w, 20 / dx_km), 1e-6), 0.0)
    streak = np.where(m, Fa - gaussian_filter(Fa, 40 / dx_km) / np.maximum(gaussian_filter(w, 40 / dx_km), 1e-6), 0.0)
    out["band_std_ms"] = float(np.std(band[ann]))
    out["streak_std_ms"] = float(np.std(streak[ann]))
    out["band_arc"], out["band_spiral_deg"] = _texture(band, m, gx, gy, rr, dx_km)
    out["streak_arc"], out["streak_spiral_deg"] = _texture(streak, m, gx, gy, rr, dx_km)
    th = np.linspace(0, 2 * math.pi, 128, endpoint=False)
    Sz = np.where(m, S, 0.0)
    amps = []
    for r in np.arange(150.0, 401.0, 10.0):
        at = [(r * np.sin(th) + half_km) / dx_km, (r * np.cos(th) + half_km) / dx_km]
        # a ring counts only if every grid point it is interpolated from has data (weight exactly 1), and the
        # score needs every ring: the amplitude grows with radius, so a mean over the rings left is another number
        if map_coordinates(w, at, order=1).min() < 1.0 - 1e-9:
            return out
        c = np.fft.rfft(map_coordinates(Sz, at, order=1)) / th.size
        if not abs(c[0]) > 1e-6:
            return out
        amps.append(2 * np.sum(np.abs(c[6:17])) / abs(c[0]))
    out["an6_16_out"] = float(np.mean(amps))
    return out


class PointMesh:
    """Delaunay triangulation of the native points within ``reach_km`` (east and north) of (lat0, lon0), in km on
    the tangent frame of that point. Built once and reused for every field and member measured near it: the
    triangulation costs three times one interpolation."""

    def __init__(self, lat, lon, lat0: float, lon0: float, reach_km: float):
        from scipy.spatial import Delaunay
        self.lat0, self.lon0, self.reach_km = float(lat0), float(lon0), float(reach_km)
        self.kx = KM_PER_DEG * math.cos(math.radians(self.lat0))
        x = ((np.asarray(lon, dtype=np.float64) - self.lon0 + 180.0) % 360.0 - 180.0) * self.kx
        y = (np.asarray(lat, dtype=np.float64) - self.lat0) * KM_PER_DEG
        self.index = np.flatnonzero((np.abs(x) <= reach_km) & (np.abs(y) <= reach_km))
        self.tri = None
        self.spacing_km = np.nan
        if self.index.size >= 100:
            self.tri = Delaunay(np.c_[x[self.index], y[self.index]])
            p = self.tri.points[self.tri.simplices]              # (triangle, corner, xy)
            edges = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2)
            self.spacing_km = float(np.median(edges))

    def local_uv(self, u, v, clat: float, clon: float, gx, gy):
        """u, v (all native points) on the local grid (gx east, gy north in the mirrored frame, km) centred at
        (clat, clon), or None when that grid reaches beyond the mesh. A linear map takes the local frame to the
        frame of the mesh, and linear interpolation in a triangle does not change under a linear map, so the
        centre need not be the point the mesh was built on. The triangles themselves are the same on the reduced
        Gaussian grids (measured: shared and own mesh agree to 1e-12 on O1280, centre 235 km away, up to 78 deg
        of latitude); on a regular lat-lon grid the cells are co-circular quads, their split can differ, and the
        scores then move a little (tilt up to 0.2 deg on a 0.08 deg grid)."""
        from scipy.interpolate import LinearNDInterpolator
        sgn = 1.0 if clat >= 0 else -1.0
        dlon0 = (clon - self.lon0 + 180.0) % 360.0 - 180.0
        qx = (dlon0 + gx / (KM_PER_DEG * math.cos(math.radians(clat)))) * self.kx
        qy = (clat + sgn * gy / KM_PER_DEG - self.lat0) * KM_PER_DEG
        if max(float(np.abs(qx).max()), float(np.abs(qy).max())) > self.reach_km:
            return None
        # southern hemisphere: mirrored frame, so v changes sign (only the speed is used downstream)
        vals = np.c_[np.asarray(u, dtype=np.float64)[self.index], sgn * np.asarray(v, dtype=np.float64)[self.index]]
        G = LinearNDInterpolator(self.tri, vals)(qx, qy)
        return G[..., 0], G[..., 1]


def streak_scores(lat, lon, u, v, clat, clon, *, dx_km: float = 9.0, half_km: float = 500.0,
                  mesh: PointMesh | None = None, max_spacing_km: float = 20.0, min_cover: float = 0.98) -> dict:
    """Measures about a given centre from native points (lat, lon deg; u, v m/s, NaN allowed).

    ``mesh``: a PointMesh of the same lat, lon that covers the local grid around the centre (the runner builds
    one per file and storm, around the first guess); all NaN when it does not. Without it the mesh is built
    here, around the centre."""
    if mesh is None:
        mesh = PointMesh(lat, lon, clat, clon, 1.1 * half_km)
    if mesh.tri is None or not mesh.spacing_km <= max_spacing_km:
        return _nan_scores()
    gx, gy, _ = _grid(half_km, dx_km)
    uv = mesh.local_uv(u, v, clat, clon, gx, gy)
    if uv is None:
        return _nan_scores()
    return measure_grid(uv[0], uv[1], dx_km=dx_km, half_km=half_km, min_cover=min_cover)
