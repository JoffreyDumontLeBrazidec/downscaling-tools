#!/usr/bin/env python3
"""Station scores of one row of a 2024 month (7 Dec 2026) = run_obs_s24_q.py of the S24 rescore (docs paper-o320-o1280/support/
20261130_paper_figs_s24/atos_jobs) with the cache and the dates as arguments. Code = downscaling-tools main 51bf4c0 (PR 65:
quaver-way defaults: station_density over every obs, per-row station sets, analysis check on each row's grid, tp <= 900 mm,
spread ddof 0, wmo date means, bounds included). Overrides only trim the run: radius 0, SEEPS off, no height classes, quaver
card regions + all + e2box, box_edge_deg 0. Fair CRPS over the row's 10 members = one draw per eefo input member.
Usage: run_obs_m24_q.py <predictions dir> <output dir> <cache dir> <yyyymmdd,yyyymmdd,...>"""
import sys
from eval.evaluators.obs_points.runner import run

pred, out, cache, dates = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
cfg = {
    "cache": cache,
    "vars": ["2t", "10ff", "msl", "tp"],
    "regions": {"all": None, "n.hem": [20.0, 90.0, -180.0, 180.0], "s.hem": [-90.0, -20.0, -180.0, 180.0],
                "tropics": [-20.0, 20.0, -180.0, 180.0], "europe": [35.0, 75.0, -12.5, 42.5],
                "e2box": [11.0, 69.0, -79.0, 39.0]},
    "height_classes": {}, "radii": [0.0], "box_edge_deg": 0.0, "seeps": False,
    "input_height_column": "h_o320_eefo_48r1", "model_height_column": "h_o1280",
    "dates": dates, "steps": list(range(12, 241, 12)),
}
print("OUT", run(pred, {}, cfg, output_dir=out, overwrite=True, run_label=pred.rstrip("/").split("/")[-1]), flush=True)
