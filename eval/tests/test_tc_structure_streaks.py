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
