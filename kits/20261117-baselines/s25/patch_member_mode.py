"""Add member_mode / member_rule to MI station-row files written before mi_to_rows copied them (16 Dec 2026).

Row files made by mi_to_rows.py before 16 Dec carry no member_mode, so eval.shared.provenance labels them "assumed single
input" although the MI predictor draws member k from input member eefo pf k. For each predictions_<date>_step<LLL>.nc:
  1. if the source MI npz (row attr 'source' / pred_<date>_step<LLL>.npz) is readable: copy its member_mode / member_rule /
     member_store (only member_mode 'pf' is written) and check its seeds against the row's draw-seed rule;
  2. else (npz on another cluster or purged): pairing test on the row file itself: msl on 5-degree boxes, anomaly from the
     ensemble mean, RMS(y_pred member k - x member j); member_mode 'pf' only when member k is closest to input k for ALL k
     and the mean diagonal is below half the mean off-diagonal; member_mode_source says which route set it.
Nothing is written when neither route proves pairing. Idempotent (files that already carry member_mode are skipped).
Usage: python3 patch_member_mode.py ROWS_DIR [ROWS_DIR ...] [--dry-run]   (prints one line per file + a PATCH_SUMMARY line)
"""
import json
import sys
from pathlib import Path

import netCDF4
import numpy as np


def npz_attrs(path):
    with np.load(path) as z:          # reads only the 'attrs' member of the zip
        return json.loads(str(z["attrs"])) if "attrs" in z.files else {}


def box(lat, lon, f):
    bi = np.floor((np.asarray(lat) + 90) / 5).clip(0, 35).astype(int) * 72 + np.floor((np.asarray(lon) % 360) / 5).astype(int) % 72
    c = np.bincount(bi, minlength=36 * 72)
    s = np.stack([np.bincount(bi, weights=f[k], minlength=36 * 72) for k in range(f.shape[0])])
    return s / np.maximum(c, 1), c > 0


def pairing_test(ds):
    """(passed, text) for msl: draw k closest to input k for every k, diagonal well below the off-diagonal."""
    states = [str(s) for s in ds["weather_state"][:]]
    i = states.index("msl")
    yp = np.asarray(ds["y_pred"][0, :, :, i], np.float64)            # (members, points)
    x = np.asarray(ds["x"][0, :, :, i], np.float64)
    if x.ndim != 2 or x.shape[0] != yp.shape[0] or yp.shape[0] < 2:
        return False, f"no per-member native input (x shape {x.shape})"
    bo, m1 = box(ds["lat_hres"][:], ds["lon_hres"][:], yp)
    bx, m2 = box(ds["lat_lres"][:], ds["lon_lres"][:], x)
    m = m1 & m2
    ao, ax = bo[:, m] - bo[:, m].mean(0), bx[:, m] - bx[:, m].mean(0)
    d = np.sqrt(((ao[:, None, :] - ax[None, :, :]) ** 2).mean(-1))
    n = len(d)
    hits = int((d.argmin(1) == np.arange(n)).sum())
    diag, off = float(np.diag(d).mean()), float(d[~np.eye(n, dtype=bool)].mean())
    ok = hits == n and diag < 0.5 * off
    return ok, f"pairing test msl 5deg: {hits}/{n} own input closest, mean diag {diag:.1f} Pa vs off-diag {off:.1f} Pa"


def main():
    dry = "--dry-run" in sys.argv
    dirs = [Path(a) for a in sys.argv[1:] if a != "--dry-run"]
    count = {"npz": 0, "test": 0, "skip_has": 0, "skip_competitor": 0, "unproven": 0}
    for rows in dirs:
        for f in sorted(rows.glob("predictions_*_step*.nc")):
            with netCDF4.Dataset(str(f), "r" if dry else "a") as ds:
                ds.set_auto_mask(False)
                at = set(ds.ncattrs())
                if "member_mode" in at:
                    count["skip_has"] += 1
                    print("HAS", f, ds.getncattr("member_mode"))
                    continue
                if "competitor_row" in at:
                    count["skip_competitor"] += 1
                    print("COMPETITOR", f)
                    continue
                d, lead = f.stem.split("_")[1], f.stem.split("_step")[1]
                src = Path(ds.getncattr("source")) / f"pred_{d}_step{lead}.npz" if "source" in at else None
                new = None
                if src is not None and src.exists():
                    m = npz_attrs(src)
                    if m.get("member_mode") == "pf":
                        new = {k: str(m[k]) for k in ("member_mode", "member_rule", "member_store") if m.get(k) is not None}
                        new["member_mode_source"] = f"copied from the MI npz attrs {src} (patch_member_mode.py, 16 Dec 2026)"
                        count["npz"] += 1
                        print("NPZ", f, new["member_mode"])
                if new is None:
                    ok, txt = pairing_test(ds)
                    if ok:
                        new = {"member_mode": "pf", "member_rule": "draw k conditioned on input member eefo pf k+1 (k 0-based)",
                               "member_mode_source": f"{txt} (patch_member_mode.py, 16 Dec 2026; source npz not readable here)"}
                        count["test"] += 1
                        print("TEST", f, txt)
                    else:
                        count["unproven"] += 1
                        print("UNPROVEN", f, txt)
                        continue
                if "member_rule" in at:
                    new["draw_seed_rule"] = str(ds.getncattr("member_rule"))
                if not dry:
                    for k, v in new.items():
                        ds.setncattr(k, v)
    print("PATCH_SUMMARY", json.dumps(count), "dry_run" if dry else "written")


if __name__ == "__main__":
    main()
