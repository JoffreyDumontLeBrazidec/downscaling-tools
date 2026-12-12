"""Score a deterministic reference forecast (e.g. the 4.4 km IFS forecast, MARS expver iekm) at the storm cases
of an existing tc_structure read, with the same centre search and the same measurements.

Why: page 09 (suite tc_dist) shows the share of members with central pressure <= p and wind >= w at the storm
cases of a model read. The 4.4 km IFS forecast is a reference curve there (owner 11 Dec 2026). It is one forecast
per date, not an ensemble, and is not in the prediction files. This tool measures it at the storm cases of the
model read (storm_ok == 1), starting the centre search from the model read's own first guess (fg_lat, fg_lon:
the 9 km ENS mean low near the IBTrACS position), with the parameters of the model read's run_meta.json.
Its output is a tc_structure-like folder (cases.csv with field "model", member 0) for
``eval.cli suite --tc-reference LABEL=DIR``.

Fields: one GRIB file per start date holding 10u, 10v and msl at the leads (``--grib "dir/iekm_sfc4_{date}.grib"``).
Needs eccodes (python bindings). Leads that the GRIB lacks are recorded as "not found", reason "no field".

    python -m eval.tools.tc_reference_score --model-read $S30/tc/G300e2_m/tc_structure \\
        --grib "/path/iekm_sfc4_{date}.grib" --leads 24 48 72 120 --label "4.4 km IFS forecast" --out OUT
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np


def read_grib(path: Path, steps: set[int], params=("10u", "10v", "msl")):
    """{step: array (point, 3) ordered 10u, 10v, msl[hPa]}, lat, lon of the first message (all must share it)."""
    import eccodes

    out: dict[int, dict[str, np.ndarray]] = {}
    lat = lon = None
    with open(path, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            try:
                sn = eccodes.codes_get(h, "shortName")
                st = int(eccodes.codes_get(h, "step"))
                if sn in params and st in steps:
                    if lat is None:
                        lat = eccodes.codes_get_array(h, "latitudes")
                        lon = eccodes.codes_get_array(h, "longitudes")
                    out.setdefault(st, {})[sn] = eccodes.codes_get_values(h)
            finally:
                eccodes.codes_release(h)
    fields = {}
    for st, d in out.items():
        if all(p in d for p in params):
            a = np.stack([d[p] for p in params], axis=-1).astype(np.float64)
            if np.nanmedian(a[:, 2]) > 5000.0:
                a[:, 2] /= 100.0
            fields[st] = a
    return fields, lat, lon


def main(argv=None):
    from eval.evaluators.tc.core.events import EVENTS
    from eval.evaluators.tc.core.grid import normalize_lon, point_mask
    from eval.evaluators.tc.core.data_types import BoundingBox
    from eval.evaluators.tc_structure.core import StructureParams, find_centre, gc_distance_km, measure_structure
    from eval.evaluators.tc_structure.runner import CASE_COLS, _bbox_tuple, _centre_outside_strip, _fmt
    from eval.shared.edge_strip import box_edge_mask, resolve_box_edge_deg

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model-read", type=Path, required=True, help="tc_structure folder (cases.csv, run_meta.json)")
    p.add_argument("--grib", required=True, help="GRIB path template with {date} (YYYYMMDD)")
    p.add_argument("--leads", type=int, nargs="+", required=True)
    p.add_argument("--label", default="reference")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    t0 = time.time()

    meta = json.loads((a.model_read / "run_meta.json").read_text())
    params = StructureParams(**meta["params"])
    with open(a.model_read / "cases.csv") as f:
        mrows = [r for r in csv.DictReader(f) if r["storm_ok"] == "1" and int(r["lead"]) in set(a.leads)]
    # one first guess per storm case (identical over the members and fields of the model read)
    cases = {}
    for r in mrows:
        cases.setdefault((r["event"], r["date"], int(r["lead"])), (float(r["fg_lat"]), float(r["fg_lon"]),
                                                                   r["fg_pmin_hpa"]))
    print(f"[tcref] {len(cases)} storm cases at leads {sorted(a.leads)} from {a.model_read}", flush=True)
    rows = []
    for date in sorted({k[1] for k in cases}):
        path = Path(a.grib.format(date=date))
        keys = sorted(k for k in cases if k[1] == date)
        fields, lat, lon = (read_grib(path, {k[2] for k in keys}) if path.exists() else ({}, None, None))
        if lat is not None:
            lon = normalize_lon(np.asarray(lon, dtype=np.float64))
            lat = np.asarray(lat, dtype=np.float64)
            inner = box_edge_mask(lat, lon, resolve_box_edge_deg())
        for ev_name, d, lead in keys:
            fg_lat, fg_lon, fg_p = cases[(ev_name, d, lead)]
            row = {c: "" for c in CASE_COLS}
            row.update(arm=a.label, event=ev_name, date=d, lead=lead, field="model", member=0, storm_ok=1, found=0,
                       fg_lat=fg_lat, fg_lon=fg_lon, fg_pmin_hpa=fg_p, file=str(path))
            if lead not in fields:
                row["reason"] = "no field"
                rows.append(row)
                continue
            arr = fields[lead]
            ev = EVENTS[ev_name]
            bbox = _bbox_tuple(ev)
            ev_mask = point_mask(lon, lat, BoundingBox(north=bbox[1], south=bbox[0], east=bbox[3], west=bbox[2]))
            msl = arr[:, 2]
            row["box_min_hpa"] = float(msl[ev_mask & inner].min()) if (ev_mask & inner).any() else np.nan
            c = _centre_outside_strip(find_centre(lat, lon, msl, ev_mask, bbox=bbox, first_guess=(fg_lat, fg_lon),
                                                  params=params), inner)
            row.update(pmin_hpa=c["pmin_hpa"], centre_lat=c["lat"], centre_lon=c["lon"])
            if not c["found"]:
                row["reason"] = c["reason"]
                rows.append(row)
                continue
            row["displacement_km"] = float(gc_distance_km(fg_lat, fg_lon, [c["lat"]], [c["lon"]])[0])
            sc, _ = measure_structure(lat, lon, np.where(inner, arr[:, 0], np.nan), np.where(inner, arr[:, 1], np.nan),
                                      c["lat"], c["lon"], params)
            row.update(found=1, **{kk: sc[kk] for kk in sc if kk in CASE_COLS})
            rows.append(row)
        n_ok = sum(1 for r in rows if r["date"] == date and r["found"] == 1)
        print(f"[tcref] {date}: {len(keys)} cases, {n_ok} found, fields at {sorted(fields)}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "cases.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CASE_COLS)
        for r in rows:
            w.writerow([_fmt(r[c]) for c in CASE_COLS])
    (a.out / "run_meta.json").write_text(json.dumps({
        "tool": "eval.tools.tc_reference_score", "label": a.label, "model_read": str(a.model_read),
        "grib": a.grib, "leads": a.leads, "params": meta["params"], "cases": len(cases),
        "found": sum(1 for r in rows if r["found"] == 1), "seconds": time.time() - t0}, indent=1) + "\n")
    print(f"[tcref] TCREF_DONE {a.out} rows {len(rows)} found {sum(1 for r in rows if r['found'] == 1)}", flush=True)


if __name__ == "__main__":
    main()
