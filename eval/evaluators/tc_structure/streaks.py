"""Organisation of the 10 m wind texture around a cyclone centre (spiral bands and fine streaks).

Added 14 Dec 2026 after the owner saw a "rotation" in IFS wind-speed maps that the model lacks
(docs epics/fine-scale-o320-o1280/in-progress/support/20261214_tc_wind_rotation/README.md). The ring scores of
``core.py`` (asym_rmw, the profile) are azimuthal means or wavenumber 1 and cannot see how the texture is oriented;
these measures can. 9 km read of 14 Dec: 50-300 km bands equal to the 9 km ENS, < 40 km streaks less aligned
(streak_arc 0.580 ENS vs 0.549 FS-242, 187 cases / 40 storms).

Method. The native points within ``half_km`` of the centre are linearly interpolated onto a ``dx_km`` local
grid (x east, y north, km; the southern hemisphere is mirrored so cyclonic = counter-clockwise). On wind speed S:
  * the azimuthal-mean profile (10 km bins) is removed: the "ring anomaly";
  * band field = ring anomaly smoothed with a 20 km Gaussian (50-300 km spiral bands);
  * streak field = ring anomaly minus its 40 km Gaussian smoothing (texture below ~40 km).
For each field, over 60-400 km from the centre:
  *_std_ms     standard deviation (m/s)
  *_arc        share of the gradient energy along the radius (0.5 = isotropic; > 0.5 = features aligned along rings)
  *_spiral_deg energy-weighted inward tilt of the features in the cyclonic sense (0 = circles or isotropic;
               synthetic 15 deg logarithmic spiral -> 14.8)
and the relative azimuthal Fourier amplitude of S on rings at 150-400 km for wavenumbers 6-16 (``an6_16_out``).
"""
from __future__ import annotations

import math

import numpy as np

STREAK_COLS = ("band_std_ms", "band_arc", "band_spiral_deg",
               "streak_std_ms", "streak_arc", "streak_spiral_deg", "an6_16_out")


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
    tot = max(float(np.sum(e2[a])), 1e-12)
    arc = float(np.sum(gr[a] ** 2) / tot)
    tx, ty = -ey, ex                                  # counter-clockwise (cyclonic after mirroring)
    fxd, fyd = -fy, fx                                # feature direction = gradient rotated by 90 deg
    s = np.sign(fxd * tx + fyd * ty)
    s[s == 0] = 1
    fxd, fyd = fxd * s, fyd * s
    inward = -(fxd * ex + fyd * ey) / (np.sqrt(fxd ** 2 + fyd ** 2) + 1e-12)
    sp = float(np.degrees(np.arcsin(np.clip(np.sum(inward[a] * e2[a]) / tot, -1, 1))))
    return arc, sp


def measure_grid(U, V, *, dx_km: float = 9.0, half_km: float = 500.0) -> dict:
    """Measures on a local grid (U, V east/north m/s, NaN = no data), centre in the middle, northern-hemisphere
    orientation (mirror southern storms before calling)."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    gx, gy, rr = _grid(half_km, dx_km)
    S = np.hypot(U, V)
    m = np.isfinite(S) & (rr <= half_km - 2 * dx_km)
    out = {c: np.nan for c in STREAK_COLS}
    if (m & (rr >= 60) & (rr <= 400)).sum() < 100:
        return out
    nb = int(half_km / 10) + 1
    b = np.minimum((rr / 10).astype(int), nb - 1)
    prof = np.bincount(b[m], weights=S[m], minlength=nb) / np.maximum(np.bincount(b[m], minlength=nb), 1)
    Fa = np.where(m, S - prof[b], 0.0)
    w = m.astype(float)
    band = np.where(m, gaussian_filter(Fa, 20 / dx_km) / np.maximum(gaussian_filter(w, 20 / dx_km), 1e-6), 0.0)
    streak = np.where(m, Fa - gaussian_filter(Fa, 40 / dx_km) / np.maximum(gaussian_filter(w, 40 / dx_km), 1e-6), 0.0)
    ann = m & (rr >= 60) & (rr <= 400)
    out["band_std_ms"] = float(np.std(band[ann]))
    out["streak_std_ms"] = float(np.std(streak[ann]))
    out["band_arc"], out["band_spiral_deg"] = _texture(band, m, gx, gy, rr, dx_km)
    out["streak_arc"], out["streak_spiral_deg"] = _texture(streak, m, gx, gy, rr, dx_km)
    th = np.linspace(0, 2 * math.pi, 128, endpoint=False)
    Sz = np.where(m, S, np.nan)
    amps = []
    for r in np.arange(150.0, 401.0, 10.0):
        ring = map_coordinates(np.nan_to_num(Sz, nan=-1.0), [(r * np.sin(th) + half_km) / dx_km,
                                                             (r * np.cos(th) + half_km) / dx_km], order=1)
        if (ring < 0).any():
            continue
        c = np.fft.rfft(ring) / ring.size
        if abs(c[0]) > 1e-6:
            amps.append(2 * np.sum(np.abs(c[6:17])) / abs(c[0]))
    out["an6_16_out"] = float(np.mean(amps)) if amps else np.nan
    return out


def streak_scores(lat, lon, u, v, clat, clon, *, dx_km: float = 9.0, half_km: float = 500.0) -> dict:
    """Measures about a given centre from native points (lat, lon deg; u, v m/s, NaN allowed)."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay
    sgn = 1.0 if clat >= 0 else -1.0
    x = ((np.asarray(lon) - clon + 180.0) % 360.0 - 180.0) * 111.2 * math.cos(math.radians(clat))
    y = (np.asarray(lat) - clat) * 111.2
    sel = (np.abs(x) <= half_km * 1.1) & (np.abs(y) <= half_km * 1.1)
    if sel.sum() < 100:
        return {c: np.nan for c in STREAK_COLS}
    gx, gy, _ = _grid(half_km, dx_km)
    # mirror the southern hemisphere (y -> -y, v -> -v) so that cyclonic is counter-clockwise
    interp = LinearNDInterpolator(Delaunay(np.c_[x[sel], sgn * y[sel]]),
                                  np.c_[np.asarray(u)[sel], sgn * np.asarray(v)[sel]])
    G = interp(gx, gy)
    return measure_grid(G[..., 0], G[..., 1], dx_km=dx_km, half_km=half_km)
