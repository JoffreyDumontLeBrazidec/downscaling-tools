"""Add member_mode / member_rule to MI station-row files written before mi_to_rows copied them (16 Dec 2026).

Row files made by mi_to_rows.py before 16 Dec carry no member_mode, so eval.shared.provenance labels them "assumed single
input" although the MI predictor draws member k from input member eefo pf k. For each predictions_<date>_step<LLL>.nc:
  * pairing test on the row file, always: msl on 5-degree boxes, anomaly from the ensemble mean, RMS(y_pred member k -
    x member j); passes when member k is closest to input k for ALL k and the mean diagonal is below half the off-diagonal;
  * source MI npz (row attr 'source' / pred_<date>_step<LLL>.npz), when readable: its member_mode must be 'pf' and its seeds
    must equal derive_draw_seed(seed_base, date, lead, k);
  * written: npz readable and says pf and seeds match and test passes (route npz+test), or npz not readable and test passes
    (route test). npz readable but not pf, seeds differing, or test failing with an npz that says pf = CONFLICT, nothing
    written. Test failing without npz = UNPROVEN, nothing written.
Files are opened read-only to decide; a write goes to <name>.part (copy), attrs set there (member_mode last), then
os.replace. Files with competitor_row or member_mode are skipped. Do not run while scoring jobs read the rows.
Usage: python3 patch_member_mode.py ROWS_DIR [ROWS_DIR ...] [--dry-run]   (one line per file + PATCH_SUMMARY)
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import netCDF4
import numpy as np


def npz_info(path):
    """(attrs dict, seeds list) of an MI npz; reads only the small members."""
    with np.load(path) as z:
        raw = z["attrs"] if "attrs" in z.files else None
        seeds = [int(s) for s in z["seeds"]] if "seeds" in z.files else None
    if raw is None:
        return {}, seeds
    raw = np.asarray(raw)
    raw = raw.reshape(-1)[0] if raw.shape else raw.item()
    if isinstance(raw, bytes):
        raw = raw.decode()
    return json.loads(str(raw)), seeds


def rule_seeds(base, date, lead, n):
    return [int(np.random.SeedSequence([int(base), int(date), int(lead), k]).generate_state(1, dtype=np.uint32)[0])
            for k in range(n)]


def box(lat, lon, f):
    bi = np.floor((np.asarray(lat) + 90) / 5).clip(0, 35).astype(int) * 72 + np.floor((np.asarray(lon) % 360) / 5).astype(int) % 72
    c = np.bincount(bi, minlength=36 * 72)
    s = np.stack([np.bincount(bi, weights=f[k], minlength=36 * 72) for k in range(f.shape[0])])
    return s / np.maximum(c, 1), c > 0


def pairing_test(ds):
    """(passed, text) for msl: draw k closest to the row's native input member k for every k."""
    states = [str(s) for s in ds["weather_state"][:]]
    if "msl" not in states:
        return False, "no msl in the row"
    i = states.index("msl")
    yp = np.asarray(ds["y_pred"][0, :, :, i], np.float64)
    x = np.asarray(ds["x"][0, :, :, i], np.float64) if "x" in ds.variables else np.zeros((0,))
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
    ok = bool(np.isfinite(d).all()) and hits == n and diag < 0.5 * off
    return ok, f"pairing test msl 5deg: {hits}/{n} own input closest, mean diag {diag:.1f} Pa vs off-diag {off:.1f} Pa"


def decide(f):
    """('HAS'|'COMPETITOR'|'WRITE'|'CONFLICT'|'UNPROVEN', text, attrs to write)."""
    with netCDF4.Dataset(str(f), "r") as ds:
        ds.set_auto_mask(False)
        at = {k: ds.getncattr(k) for k in ds.ncattrs()}
        if "member_mode" in at:
            return "HAS", str(at["member_mode"]), {}
        if "competitor_row" in at:
            return "COMPETITOR", str(at["competitor_row"])[:60], {}
        ok, txt = pairing_test(ds)
    date, lead = f.stem.split("_")[1], int(f.stem.split("_step")[1])
    src = Path(str(at["source"])) / f"pred_{date}_step{lead:03d}.npz" if "source" in at else None
    new = {}
    if "member_rule" in at:
        new["draw_seed_rule"] = str(at["member_rule"])
    if src is not None and src.exists():
        m, seeds = npz_info(src)
        if m.get("member_mode") != "pf":
            return "CONFLICT", f"npz {src} member_mode {m.get('member_mode')!r}; {txt}", {}
        if seeds is None or seeds != rule_seeds(m.get("seed_base", 1234), date, lead, len(seeds)):
            return "CONFLICT", f"npz {src} seeds do not follow derive_draw_seed; {txt}", {}
        if not ok:
            return "CONFLICT", f"npz {src} says pf but {txt}", {}
        new.update({k: str(m[k]) for k in ("member_rule", "member_store") if m.get(k) is not None})
        new["member_mode_source"] = f"MI npz attrs {src} (seeds checked) + {txt} (patch_member_mode.py, 16 Dec 2026)"
    else:
        if not ok:
            return "UNPROVEN", txt, {}
        new["member_rule"] = "draw k paired with the row's native x member k (pairing test)"
        new["member_mode_source"] = f"{txt}; source npz not readable here (patch_member_mode.py, 16 Dec 2026)"
    new["member_mode"] = "pf"          # last: it is the skip marker
    return "WRITE", txt, new


def write(f, new):
    part = f.with_name(f.name + ".part")
    shutil.copy2(f, part)
    with netCDF4.Dataset(str(part), "a") as ds:
        for k, v in new.items():
            ds.setncattr(k, v)
    os.replace(part, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rows", nargs="+", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    count = {k: 0 for k in ("written", "has", "competitor", "conflict", "unproven", "error")}
    for rows in a.rows:
        if not rows.is_dir():
            raise SystemExit(f"not a directory: {rows}")
        for f in sorted(rows.glob("predictions_*_step*.nc")):
            try:
                kind, txt, new = decide(f)
                if kind == "WRITE" and not a.dry_run:
                    write(f, new)
            except Exception as e:  # noqa: BLE001  one bad file must not stop the set
                kind, txt = "ERROR", f"{type(e).__name__}: {e}"
            count[{"WRITE": "written"}.get(kind, kind.lower())] += 1
            print(kind, f, txt, flush=True)
    print("PATCH_SUMMARY", json.dumps(count), "dry_run" if a.dry_run else "written", flush=True)


if __name__ == "__main__":
    main()
