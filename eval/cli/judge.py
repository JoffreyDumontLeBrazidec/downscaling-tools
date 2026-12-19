"""``eval.cli judge``: run the run-judging protocol on a run and its reference, write the read.

The protocol is docs ``skills/downscaling-evaluation/references/run-judging-protocol.md``
(standing rule 18): one fixed instrument, the run and its reference on the same cases, and a
read in the owner's order 1) physical structure 2) spectra 3) extremes 4) scores. This command:

1. runs the protocol's evaluators on both prediction directories, each into
   ``<output-dir>/<label>/evaluators/<name>/`` (finished evaluators are skipped on a rerun):
   ``shape`` (on one box both runs hold), ``tc_structure``, ``texture``, ``wind_extremes``,
   ``box_spectra``, ``probabilistic``, and ``precip_dist`` and ``tp_maps`` when the run predicts ``tp``;
2. draws the fixed ``zoom_maps``: the Alps box (43-49 N, 4-16 E) on the Alps case and the storm
   box (12 degrees around the truth's msl minimum) on the storm case, the run and the reference
   side by side, wind10m and 2t, value and fine part, then the ``scales`` layout (residuals
   against the input split at 400 km into large-scale change and fine detail, truth and each
   arm) and the ``fronts`` layout (wind, temperature, its gradient, isobars); analysis only;
3. writes ``read.md``, a ``## Run read:`` section with the header (reference, instrument,
   sampler and seeds read from the files) and the four parts filled with the numbers above, or
   "Not available: <reason>" where an evaluator could not run. The verdict lines are left for
   the reader (marked TODO), except that part 4 labels every (variable, band) with the
   owner's rule 32 v2 on the scores (``eval.evaluators.probabilistic.core.verdict``): a CRPS
   win is tested on the centre (ensemble-mean RMSE better) and on the calibration (the 95 %
   bootstrap interval of the corrected spread/RMSE fully inside [0.95, 1.05]; fully outside
   is "outside", crossing an edge is "undecided"); "better model" needs both, the other
   outcomes are named ("better centre, calibration outside 0.05 (closer to / further from 1
   than reference)", "better centre, calibration undecided", "better calibration, not
   better centre", "CRPS win, neither centre nor calibration", "CRPS win, calibration
   undecided"); CRPS losses are "worse CRPS"; a difference within two paired standard errors
   over dates is a "tie", a harness label. The labels are given on the full field, the full
   field on the inner points (``full_inner``) and the fine part; the large part is reported,
   not judged (its scales come from the input). The bands are not additive (P_L is a
   taper). The probabilistic evaluator runs with the scale split on (full field, large and
   fine part at 400 km) unless ``--no-scale-split``. When the docs repo is found
   (``$DOCS_ROOT`` or ``~/dev/docs``), ``scripts/check_run_read.py`` is run on it.

Seeds (standing rule 31): the files of the new predictor carry ``seeds``, ``seed_rule``,
``seed_base`` and ``seed_formula``. The read warns loudly when either arm lacks them (old
seeding, not comparable with seed-locked arms) or when the two arms' seeds differ on a date;
it never fails on it.

It predicts nothing: both directories must already hold ``predictions_<date>_step<NNN>.nc``.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from eval.cli._common import Command, add_common_args

LOG = logging.getLogger(__name__)

SUMMARY = "Judge a run against its reference with the run-judging protocol and write the read."

PROTOCOL_EVALUATORS = ["shape", "tc_structure", "texture", "wind_extremes", "box_spectra",
                       "probabilistic"]
MAP_VARIABLES = ["wind10m", "2t"]
MAP_STATES = {"wind10m": ("10u", "10v"), "2t": ("2t",)}   # weather states each map variable needs
MAP_FIELDS = ["value", "fine"]
MAP_LAYOUTS = ["scales", "fronts"]
LAYOUT_STATES = {"scales": ("10u", "10v"), "fronts": ("10u", "10v", "msl")}   # states each layout needs
SPECTRA_TABLE_VARS = ["10u", "2t"]
SCORE_VARS = ["10u", "10v", "10ff", "2t", "msl", "tp"]
SCORE_BANDS = ["full", "full_inner", "large", "fine"]
SEED_ATTRS = ("seeds", "seed_rule", "seed_base", "seed_formula")
STORM_HALF_DEG = 6.0


def register(subparsers) -> argparse.ArgumentParser:
    p = subparsers.add_parser("judge", help=SUMMARY, description=__doc__.split("\n\n")[0],
                              formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--run", required=True, metavar="LABEL=DIR",
                   help="The run judged: a label and its predictions directory.")
    p.add_argument("--reference", required=True, metavar="LABEL=DIR",
                   help="Its reference on the same instrument (donor, parent or control).")
    p.add_argument("--output-dir", required=True, help="Where the read and every output go.")
    p.add_argument("--step", type=int, default=24, help="Lead time in hours (protocol: 24).")
    p.add_argument("--dates", default=None,
                   help="Comma-separated case dates (default: every date both directories hold).")
    p.add_argument("--member", type=int, default=1, help="Member drawn on the maps (default 1).")
    p.add_argument("--alps-date", default="20230226", help="Case of the Alps maps (default 20230226).")
    p.add_argument("--storm", default="franklin:20230829", metavar="EVENT:DATE",
                   help="Storm box of the maps: a tc event and its date (default franklin:20230829).")
    p.add_argument("--shape-box", default="auto",
                   help="Box of the shape statistics: auto (north_atlantic when the files hold it, "
                        "else tc_atlantic), a name of eval/evaluators/shape/boxes.py, or lat_min,lat_max,lon_min,lon_max.")
    p.add_argument("--score-domain", default="europe",
                   help="Domain of the probabilistic scores quoted in the read (default europe).")
    p.add_argument("--skip", default="",
                   help="Comma-separated evaluators (or 'zoom_maps') not to run; the read says so.")
    p.add_argument("--weights", default=None,
                   help="Weights of the two runs, e.g. 'EMA-10000 / raw' (not recorded in the files).")
    p.add_argument("--note", action="append", default=None, metavar="TEXT",
                   help="A sentence about the instrument the files do not record, printed in the read's "
                        "header (repeatable), e.g. that every member shares one input.")
    p.add_argument("--no-scale-split", action="store_true", default=False,
                   help="Score the full field only (no large/fine split at 400 km in part 4).")
    p.add_argument("--overwrite", action="store_true", default=False,
                   help="Re-run evaluators that already finished.")
    p.add_argument("--opt", action="append", default=None, metavar="BLOCK.KEY=VALUE",
                   help="Set one key of a lane block, as in `evaluate` (repeatable).")
    return p


# --------------------------------------------------------------------------- helpers

def parse_label(text: str, flag: str) -> tuple[str, Path]:
    label, sep, path = text.partition("=")
    if not sep or not label or not path:
        raise SystemExit(f"{flag} {text!r}: expected LABEL=DIR")
    return label.strip(), Path(path).expanduser()


def file_facts(pred_dir: Path, step: int) -> dict:
    """Dates, members, grid size and the recorded settings of a predictions directory."""
    import netCDF4

    from eval.discovery.predictions import find_predictions
    from eval.evaluators.box_spectra.runner import _decode_states

    files = [p for p in find_predictions(pred_dir) if p.step == step]
    facts = {"dates": sorted({p.date for p in files}), "n_files": len(files), "seeds_by_date": {}}
    if not files:
        return facts
    with netCDF4.Dataset(str(files[0].path)) as d:
        facts["n_points"] = len(d.dimensions["grid_point_hres"])
        facts["n_members"] = len(d.dimensions["ensemble_member"])
        facts["states"] = _decode_states(d["weather_state"]) if "weather_state" in d.variables else []
        lat = d["lat_hres"][:]
        lon = d["lon_hres"][:]
        facts["lat_range"] = [float(lat.min()), float(lat.max())]
        facts["lon_range"] = [float(lon.min()), float(lon.max())]
        for key in ("checkpoint_id", "sampling_config_json", "member_ids"):
            if key in d.ncattrs():
                facts[key] = str(d.getncattr(key))
    # rule 31: the per-draw seeds of every date (attributes only, so every file is cheap to open);
    # absent on files of the old predictor, and never a reason to stop
    for f in files:
        try:
            with netCDF4.Dataset(str(f.path)) as d:
                attrs = {k: d.getncattr(k) for k in SEED_ATTRS if k in d.ncattrs()}
        except Exception as exc:  # noqa: BLE001 - reported in the read
            LOG.warning("judge: could not read the seed attributes of %s: %s", f.path, exc)
            continue
        if "seeds" in attrs:
            facts["seeds_by_date"][f.date] = str(attrs["seeds"])
        for key in ("seed_rule", "seed_base", "seed_formula"):
            if key in attrs and key not in facts:
                facts[key] = str(attrs[key])
    return facts


def seed_line(facts: dict) -> str:
    """How one arm was seeded, from its file attributes (rule 31)."""
    if not facts.get("seeds_by_date"):
        return "no per-draw seeds in the files (old seeding)"
    return (f"seed_rule {facts.get('seed_rule', '?')}, base {facts.get('seed_base', '?')}, "
            f"seeds recorded on {len(facts['seeds_by_date'])} date(s)")


def seed_warnings(run_facts: dict, ref_facts: dict, run_label: str, ref_label: str) -> list[str]:
    """Rule 31 warnings for the header: missing seeds on either arm, or seeds that differ by date."""
    out = []
    lacking = [lab for lab, f in ((run_label, run_facts), (ref_label, ref_facts)) if not f.get("seeds_by_date")]
    if lacking:
        out.append(f"RULE 31, SEEDS: {' and '.join(lacking)} carr{'y' if len(lacking) > 1 else 'ies'} no per-draw "
                   "seeds in the files (old seeding: not comparable with seed-locked arms; member k of the two "
                   "arms is not drawn from the same noise)")
        return out
    for key in ("seed_rule", "seed_formula"):
        if run_facts.get(key) != ref_facts.get(key):
            out.append(f"RULE 31, SEEDS: the two arms were seeded under different rules ({key}: "
                       f"{run_facts.get(key)!r} against {ref_facts.get(key)!r})")
    a, b = run_facts["seeds_by_date"], ref_facts["seeds_by_date"]
    differ = sorted(d for d in set(a) & set(b) if a[d] != b[d])
    if differ:
        shown = ", ".join(differ[:5]) + (" ..." if len(differ) > 5 else "")
        out.append(f"RULE 31, SEEDS: the two arms' seeds differ on {len(differ)} date(s) at this lead ({shown}): "
                   "the arm differences are not paired by common random numbers (bases "
                   f"{run_facts.get('seed_base')} / {ref_facts.get('seed_base')})")
    return out


def choose_shape_box(spec: str, facts: dict) -> str:
    """The shape box: north_atlantic when the files hold it, else the epic's tc_atlantic."""
    if spec != "auto":
        return spec
    from eval.shared.regions import NORTH_ATLANTIC

    la0, la1, lo0, lo1 = NORTH_ATLANTIC
    lat = facts.get("lat_range", [0, 0])
    lon = facts.get("lon_range", [0, 0])
    lon_n = sorted(((v + 180.0) % 360.0) - 180.0 for v in lon)
    holds_lat = lat[0] <= la0 and lat[1] >= la1
    holds_lon = (lon[1] - lon[0] > 300.0) or (lon_n[0] <= lo0 and lon_n[1] >= lo1)
    return "north_atlantic" if holds_lat and holds_lon else "tc_atlantic"


def sampler_line(facts: dict) -> str:
    raw = facts.get("sampling_config_json")
    if not raw:
        return "not recorded in the files"
    try:
        cfg = json.loads(raw)
    except ValueError:
        return raw[:200]
    if not isinstance(cfg, dict):
        return raw[:200]
    from manual_inference.prediction.sampler_spec import describe_sampler, is_flow_map

    if is_flow_map(cfg):  # e.g. "jumps 2 from sigma 80 (flow_map)"
        return f"{describe_sampler(cfg)} (flow_map)"
    keys = (
        "num_steps",
        "steps",
        "S_churn",
        "churn",
        "S_noise",
        "sigma_max",
        "sigma_min",
        "rho",
        "sampler",
        "correction_steps",  # corrector passes per denoiser call (edm correction checkpoints)
    )
    picked = {k: cfg[k] for k in keys if k in cfg}
    return json.dumps(picked or cfg, sort_keys=True)[:300]


def flow_map_sampler_note(run_raw: str, ref_raw: str) -> str | None:
    """The sampler warning when a flow-map run (jumps) is read against another sampler, else None.

    A flow-map run against an EDM run of its parent checkpoint compares samplers on purpose;
    what must match is the start sigma (both from sigma 80 in the protocol).
    """
    from manual_inference.prediction.sampler_spec import describe_sampler, is_flow_map

    try:
        run_cfg, ref_cfg = json.loads(run_raw), json.loads(ref_raw)
    except ValueError:
        return None
    if not (is_flow_map(run_cfg) or is_flow_map(ref_cfg)):
        return None
    note = (f"the two arms sample differently by design ({describe_sampler(run_cfg)} against "
            f"{describe_sampler(ref_cfg)})")
    if float(run_cfg.get("sigma_max", -1)) != float(ref_cfg.get("sigma_max", -2)):
        note += "; their start sigmas differ, so this is not the same-start comparison of the protocol"
    return note


def storm_centre(pred_dir: Path, date: str, step: int, member: int, event: str):
    """(lat, lon, pmin hPa) of the truth's msl minimum inside the event box, or None."""
    import netCDF4
    import numpy as np

    from eval.evaluators.tc.core.events import EVENTS

    path = pred_dir / f"predictions_{date}_step{step:03d}.nc"
    if not path.exists() or event not in EVENTS:
        return None
    bb = EVENTS[event].bbox
    from eval.evaluators.box_spectra.runner import _decode_states

    with netCDF4.Dataset(str(path)) as d:
        states = _decode_states(d["weather_state"])
        if "msl" not in states:
            return None
        lat = np.asarray(d["lat_hres"][:], dtype=float)
        lon = ((np.asarray(d["lon_hres"][:], dtype=float) + 180.0) % 360.0) - 180.0
        m = (lat >= bb.south) & (lat <= bb.north) & (lon >= bb.west) & (lon <= bb.east)
        if not m.any():
            return None
        v = d["y"]
        key = []
        for dim in v.dimensions:
            if dim == "sample":
                key.append(0)
            elif dim == "ensemble_member":
                ids = [int(x) for x in d["ensemble_member"][:]] if "ensemble_member" in d.variables \
                    else list(range(1, len(d.dimensions["ensemble_member"]) + 1))
                key.append(ids.index(member) if member in ids else 0)
            elif dim == "weather_state":
                key.append(states.index("msl"))
            else:
                key.append(slice(None))
        msl = np.asarray(v[tuple(key)], dtype=float).reshape(-1)
    i = np.flatnonzero(m)[int(np.argmin(msl[m]))]
    p = msl[i] / 100.0 if msl[i] > 2000.0 else msl[i]
    return float(lat[i]), float(lon[i]), float(p)


# --------------------------------------------------------------------------- running

def lane_for_arm(lane_config: dict, *, step: int, dates: list[str], shape_box: str,
                 states: list[str], scale_split: bool = True) -> dict:
    """The lane configuration with the protocol's settings in the evaluator blocks."""
    cfg = copy.deepcopy(lane_config)

    def block(name):
        cfg[name] = dict(cfg.get(name) or {})
        return cfg[name]

    for name in PROTOCOL_EVALUATORS + ["precip_dist", "tp_maps"]:
        b = block(name)
        b["steps"] = [step]
        if dates:
            b["dates"] = list(dates)
    block("shape")["box"] = shape_box
    block("tp_maps")["dates"] = list(dates or [])[:3]  # stills of three cases are enough for the read
    score_vars = [v for v in SCORE_VARS if v in states or (v == "10ff" and "10u" in states)]
    block("probabilistic").setdefault("weather_states", score_vars)
    probabilistic = block("probabilistic")
    domains = list(probabilistic.get("domains") or ["n.hem", "tropics", "s.hem", "europe"])
    if "europe" not in domains:
        domains.append("europe")
    probabilistic["domains"] = domains
    # the read wants the bands (off by default in the evaluator, see its docstring)
    probabilistic.setdefault("scale_split", bool(scale_split))
    probabilistic.setdefault("rank_histogram", True)
    return cfg


def _evaluator_outcome(out_dir: Path, name: str, *, since: datetime) -> str:
    """What _run_evaluators did with one evaluator, from the status.json entry it wrote in this call: "ran", a
    reuse of a complete earlier result, or a skip with its reason. Before 19 Dec 2026 judge wrote "ran" for all
    three (Codex review 1, usability item 3)."""
    try:
        entry = json.loads((out_dir / "evaluators" / "status.json").read_text()).get(name) or {}
    except (OSError, ValueError):
        entry = {}
    try:
        fresh = datetime.fromisoformat(str(entry["timestamp_utc"])) >= since
    except (KeyError, ValueError, TypeError):
        fresh = False
    if not fresh:
        return "not run? no status entry from this call (retired or unknown evaluator, or status.json not writable)"
    state, detail = entry.get("status"), entry.get("detail", "")
    if state == "ran":
        return "ran"
    marker = out_dir / "evaluators" / name / ".complete"
    if state == "skipped" and not detail and marker.exists():
        when = marker.read_text().strip()[:16].replace("T", " ")
        return f"reused (complete result of {when} UTC; --overwrite to run again)"
    return f"{state}: {detail[:300]}" if detail else str(state)


def run_evaluators(pred_dir: Path, lane_config: dict, names: list[str], out_dir: Path,
                   label: str, overwrite: bool) -> dict[str, str]:
    """Run each evaluator on its own, so one failure leaves the others; returns name -> status."""
    from eval.cli.evaluate import _run_evaluators

    status = {}
    for name in names:
        t0 = datetime.now(timezone.utc)
        try:
            _run_evaluators(pred_dir, lane_config, [name], out_dir, overwrite=overwrite,
                            run_label=label)
            status[name] = _evaluator_outcome(out_dir, name, since=t0)
        except Exception as exc:  # noqa: BLE001 - reported in the read
            LOG.error("judge: %s on %s failed: %s", name, label, exc)
            causes = [ln[2:] for ln in str(exc).splitlines() if ln.startswith("- ")]
            status[name] = f"failed: {(causes[0] if causes else str(exc) or type(exc).__name__)[:300]}"
    return status


def draw_maps(runs: dict[str, Path], out_dir: Path, *, date: str, step: int, member: int,
              extent: list[float], tag: str) -> tuple[list[str], str | None]:
    """zoom_maps for one box: every variable and field; returns (png paths, failure)."""
    from eval.evaluators.zoom_maps.core.plot_member_wind_maps import build_arg_parser, run as zm_run

    missing = [lab for lab, d in runs.items() if not (d / f"predictions_{date}_step{step:03d}.nc").exists()]
    if missing:
        return [], f"no predictions_{date}_step{step:03d}.nc for {', '.join(missing)}"
    import netCDF4

    from eval.evaluators.box_spectra.runner import _decode_states

    lat_min, lat_max, lon_min, lon_max = extent
    box_dir = out_dir / tag
    box_dir.mkdir(parents=True, exist_ok=True)
    before = set(box_dir.glob("*.png"))
    # a map variable is drawn only when every run's file carries its states (a 2t-only run has no wind10m map)
    states = None
    for d in runs.values():
        with netCDF4.Dataset(str(d / f"predictions_{date}_step{step:03d}.nc")) as ds:
            have = set(_decode_states(ds["weather_state"]))
        states = have if states is None else states & have
    variables = [v for v in MAP_VARIABLES if set(MAP_STATES[v]) <= states]
    if not variables:
        return [], f"the files carry none of the map variables {MAP_VARIABLES} (states {sorted(states)})"
    if len(variables) < len(MAP_VARIABLES):
        LOG.info("judge: zoom_maps %s: drawing %s only (the files carry %s)", tag, variables, sorted(states))
    try:
        for var in variables:
            for field in MAP_FIELDS:
                argv = [a for lab, d in runs.items() for a in ("--run", f"{lab}={d}")]
                argv += ["--date", date, "--step", str(step), "--member", str(member),
                         "--extent", str(lon_min), str(lon_max), str(lat_min), str(lat_max),
                         "--region-tag", tag, "--variable", var, "--field", field,
                         "--output-dir", str(box_dir)]
                zm_run(build_arg_parser().parse_args(argv))
        # the large/fine split of the residuals against the input, and the trough and front view
        # (analysis only, the outputs are never filtered; ablation note s15.10)
        # (wind is needed by both layouts; fronts also needs msl and a temperature)
        for layout in [lay for lay in MAP_LAYOUTS if set(LAYOUT_STATES[lay]) <= states
                       and (lay != "fronts" or {"t_850", "2t"} & states)]:
            argv = [a for lab, d in runs.items() for a in ("--run", f"{lab}={d}")]
            argv += ["--layout", layout, "--date", date, "--step", str(step), "--member", str(member),
                     "--extent", str(lon_min), str(lon_max), str(lat_min), str(lat_max),
                     "--region-tag", tag, "--output-dir", str(box_dir)]
            zm_run(build_arg_parser().parse_args(argv))
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - reported in the read; zoom_maps exits on bad input
        return [], f"zoom_maps failed: {exc}"
    pngs = sorted(set(box_dir.glob("*.png")) - before) or sorted(box_dir.glob("*.png"))
    return [str(p) for p in pngs], None


# --------------------------------------------------------------------------- the read

def _fmt(v, nd=3):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if f != f else f"{f:.{nd}f}"


def _shape_rows(results: Path, step: int) -> dict:
    """{(var, field, statistic): (mean, se)} for the mid band, pooled window."""
    path = results / "summary.json"
    if not path.exists():
        return {}
    rows = json.loads(path.read_text())["rows"]
    windows = {r["window"] for r in rows}
    pooled = "all" if "all" in windows else ("both" if "both" in windows else sorted(windows)[0])
    return {(r["var"], r["field"], r["statistic"]): (r["mean"], r["se_date"]) for r in rows
            if r["window"] == pooled and r["band"] == "mid" and int(r["step"]) == step}


def part_structure(arms: dict, maps: dict, shape_box: str, step: int) -> list[str]:
    run, ref = arms["run"], arms["reference"]
    lines = ["### 1. Physical structure"]
    for tag, (pngs, why) in maps.items():
        if why:
            lines.append(f"- zoom_maps {tag}: Not available: {why}")
        else:
            folder = Path(pngs[0]).parent
            lines.append(f"- zoom_maps {tag}: `{folder}`, {len(pngs)} panels (input, truth, {run['label']}, "
                         f"{ref['label']}; wind10m and 2t; value and fine part; member {arms['member']}; one "
                         "colour scale per variable and field; plus the scales layout, residuals against the "
                         "input split at 400 km for truth and each arm, and the fronts layout). By eye: TODO")
    a, b = _shape_rows(run["eval"] / "shape", step), _shape_rows(ref["eval"] / "shape", step)
    if a and b:
        lines += [f"- Shape, elongation of the residual's features (box {shape_box}, 40-109 km band, date-clustered "
                  "standard error in brackets):", "",
                  f"| var | statistic | {run['label']} | {ref['label']} | truth |", "|---|---|---|---|---|"]
        for var in ("10u", "10v"):
            for st, name in (("elong_frac_gt3", "elongated fraction (> 3:1)"),
                             ("ell_ratio_median", "autocorrelation axis ratio")):
                if (var, "draw", st) not in a:
                    continue
                cell = lambda d, f: f"{_fmt(d[(var, f, st)][0])} ({_fmt(d[(var, f, st)][1])})" \
                    if (var, f, st) in d else "n/a"  # noqa: E731
                lines.append(f"| {var} | {name} | {cell(a, 'draw')} | {cell(b, 'draw')} | {cell(a, 'truth')} |")
        lines.append("")
    else:
        lines.append(f"- Shape (elongation): Not available: {run['status'].get('shape', 'not run')} / "
                     f"{ref['status'].get('shape', 'not run')}")
    lines += part_rotation(run, ref, step)
    for name in ("texture", "wind_extremes"):
        st = run["status"].get(name, "not run")
        lines.append(f"- {name}: `{run['eval'] / name}` and `{ref['eval'] / name}` ({st})")
    lines.append("- Verdict on structure: TODO")
    return lines


def _tc_summary(results: Path) -> dict:
    path = results / "summary.json"
    return json.loads(path.read_text()).get("events", {}) if path.exists() else {}


def storms_found(a: dict, b: dict, band: str) -> list[str]:
    """Events where tc_structure found the storm in the run, the reference and the truth."""
    def found(s, e, field):
        return bool(s.get(e, {}).get(band, {}).get("fields", {}).get(field))
    return sorted(e for e in a if found(a, e, "model") and found(a, e, "truth") and found(b, e, "model"))


def part_rotation(run: dict, ref: dict, step: int) -> list[str]:
    a, b = _tc_summary(run["eval"] / "tc_structure"), _tc_summary(ref["eval"] / "tc_structure")
    band = str(step)
    events = storms_found(a, b, band)
    if not events:
        why = run["status"].get("tc_structure", "not run")
        return [f"- Rotation (tc_structure vorticity): Not available: no storm found at +{step} h in both runs ({why})"]
    lines = ["- Rotation (tc_structure: mean vorticity inside 50 / 100 / 200 km in 1e-5 s-1, radius of maximum "
             "wind in km):", "", f"| storm | {run['label']} | {ref['label']} | truth |", "|---|---|---|---|"]
    for e in events:
        def cell(summary, field):
            f = summary[e][band]["fields"].get(field) or {}
            z = [_fmt(1e5 * float(f[k]["value"]), 1) if k in f and f[k]["value"] is not None else "n/a"
                 for k in ("zeta50_s", "zeta100_s", "zeta200_s")]
            rmw = _fmt(f["rmw_km"]["value"], 0) if "rmw_km" in f else "n/a"
            return f"{' / '.join(z)}; RMW {rmw}"
        lines.append(f"| {e} | {cell(a, 'model')} | {cell(b, 'model')} | {cell(a, 'truth')} |")
    lines.append("")
    return lines


def part_spectra(arms: dict) -> list[str]:
    from eval.evaluators.box_spectra.runner import TARGET_NOTE, read_bins

    run, ref = arms["run"], arms["reference"]
    pa, pb = run["eval"] / "box_spectra" / "bins.csv", ref["eval"] / "box_spectra" / "bins.csv"
    lines = ["### 2. Spectra"]
    if not (pa.exists() and pb.exists()):
        return lines + [f"- Amplitude per bin, full field and residual: Not available: "
                        f"{run['status'].get('box_spectra', 'not run')} / {ref['status'].get('box_spectra', 'not run')}"]
    meta = json.loads((run["eval"] / "box_spectra" / "run_meta.json").read_text())
    rows_a = [r for r in read_bins(pa) if r["scope"] == "all"]
    rows_b = {(r["variable"], r["bin_centre_km"]): r for r in read_bins(pb) if r["scope"] == "all"}
    lines.append(f"Amplitude ratio to the truth per bin (rule 14), full field and residual, box {meta['box']}, "
                 f"{meta['method']} sampling; aligned part = coherence x full-field ratio; "
                 f"{meta.get('target_note', TARGET_NOTE)}. All variables and per-date rows: `{pa}`, `{pb}`.")
    for var in SPECTRA_TABLE_VARS:
        sub = [r for r in rows_a if r["variable"] == var and 15.0 <= float(r["bin_centre_km"]) <= 600.0]
        if not sub:
            continue
        lines += ["", f"{var} (draws {sub[0]['n_draws']}):", "",
                  f"| km | {run['label']} full field | {run['label']} residual | {ref['label']} full field | "
                  f"{ref['label']} residual | {run['label']} aligned | {ref['label']} aligned | input/truth |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sub:
            o = rows_b.get((var, r["bin_centre_km"]), {})
            lines.append(f"| {float(r['bin_centre_km']):.1f} | {_fmt(r['ratio_full'])} | {_fmt(r['ratio_resid'])} | "
                         f"{_fmt(o.get('ratio_full'))} | {_fmt(o.get('ratio_resid'))} | {_fmt(r['aligned'])} | "
                         f"{_fmt(o.get('aligned'))} | {_fmt(r['ratio_interp_to_truth'])} |")
    lines += ["", f"Figures: `{run['eval'] / 'box_spectra' / 'box_spectra_ladder.png'}` and the reference's.",
              "- Verdict on spectra: TODO"]
    return lines


def part_extremes(arms: dict, step: int) -> list[str]:
    run, ref = arms["run"], arms["reference"]
    a, b = _tc_summary(run["eval"] / "tc_structure"), _tc_summary(ref["eval"] / "tc_structure")
    band = str(step)
    lines = ["### 3. Extremes"]
    events = storms_found(a, b, band)
    if events:
        lines += ["Peak wind (maximum 10 m wind within 300 km, m/s) and minimum msl (hPa) per storm, mean over "
                  "members (standard error):", "",
                  f"| storm | {run['label']} | {ref['label']} | truth |", "|---|---|---|---|"]
        for e in events:
            def cell(s, field):
                f = s[e][band]["fields"].get(field) or {}
                w, p = f.get("maxwind300_ms", {}), f.get("pmin_hpa", {})
                return (f"{_fmt(w.get('value'), 1)} ({_fmt(w.get('se'), 1)}) m/s, "
                        f"{_fmt(p.get('value'), 1)} ({_fmt(p.get('se'), 1)}) hPa")
            lines.append(f"| {e} | {cell(a, 'model')} | {cell(b, 'model')} | {cell(a, 'truth')} |")
        lines.append("")
    else:
        lines.append(f"- Peak wind and minimum msl per storm: Not available: no storm found at +{step} h in both "
                     f"runs ({run['status'].get('tc_structure', 'not run')})")
    if "precip_dist" in run["status"]:
        lines.append(f"- Rain tail (tp p99, p99.9, maximum): `{run['eval'] / 'precip_dist'}` "
                     f"({run['status']['precip_dist']})")
    lines.append("- Verdict on extremes: TODO")
    return lines


def _scores(results: Path, step: int, domain: str) -> dict:
    import csv

    path = results / "summary_by_lead.csv"
    if not path.exists():
        return {}
    with open(path) as fh:
        return {(r["weather_state"], r["metric"]): r["mean"] for r in csv.DictReader(fh)
                if int(r["step"]) == step and r["domain"] == domain}


def _calibration(results: Path, step: int, domain: str) -> dict:
    """{(var, band): row} of calibration_by_lead.csv (the owner's calibration read)."""
    import csv

    path = results / "calibration_by_lead.csv"
    if not path.exists():
        return {}
    with open(path) as fh:
        return {(r["weather_state"], r.get("band", "full")): r for r in csv.DictReader(fh)
                if int(r["step"]) == step and r["domain"] == domain}


def _fcrps_by_date(results: Path, step: int, domain: str) -> dict:
    """{(var, band): {date: fair CRPS}} from band_scores_by_lead.csv, for the paired standard error."""
    import csv

    path = results / "band_scores_by_lead.csv"
    out: dict = {}
    if not path.exists():
        return out
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if int(r["step"]) == step and r["domain"] == domain and r["metric"] == "fcrps":
                try:
                    out.setdefault((r["weather_state"], r.get("band", "full")), {})[r["date"]] = float(r["value"])
                except ValueError:
                    continue
    return out


def _rank_rows(results: Path, step: int, domain: str) -> dict:
    import csv

    path = results / "rank_histograms.csv"
    if not path.exists():
        return {}
    with open(path) as fh:
        return {r["weather_state"]: r for r in csv.DictReader(fh) if int(r["step"]) == step and r["domain"] == domain}


def score_labels(a: dict, b: dict, pa: dict, pb: dict) -> dict:
    """{(var, band): (label, diff mean, diff se, n)} with the owner's rule; see core.verdict.

    The large band gets ``NOT_JUDGED`` instead of a label: its scales come from the input.
    """
    from eval.evaluators.probabilistic.core.verdict import (
        JUDGED_BANDS, NOT_JUDGED, paired_difference, verdict_label,
    )

    out = {}
    for key in sorted(set(a) & set(b)):
        ra, rb = a[key], b[key]
        mean, se, n = paired_difference(pa.get(key, {}), pb.get(key, {}))
        if key[1] not in JUDGED_BANDS:
            out[key] = (NOT_JUDGED, mean, se, n)
            continue
        label = verdict_label(ra.get("fcrps_mean"), rb.get("fcrps_mean"), ra.get("rmse_ens_mean"),
                              rb.get("rmse_ens_mean"), ra.get("spread_skill_ratio_corrected"),
                              ref_ratio_corrected=rb.get("spread_skill_ratio_corrected"),
                              run_ratio_lo=ra.get("spread_skill_ratio_corrected_lo95"),
                              run_ratio_hi=ra.get("spread_skill_ratio_corrected_hi95"),
                              crps_diff_se=se if n > 1 else None)
        out[key] = (label, mean, se, n)
    return out


def _score_provenance_lines(ra: Path, rb: Path, label_a: str, label_b: str) -> list[str]:
    """The label every gridded score table carries (audit 5 Nov 2026, rule 34): these scores are against the
    forecast target, not observations, and the file's ensemble construction is named for both arms. Files that
    hold M generative draws from one input are called what they are: a single-input diffusion diagnostic."""
    from eval.shared.provenance import is_single_input

    def construction(path: Path) -> str:
        f = path / "probabilistic_summary.json"
        if not f.exists():
            return "not recorded (older evaluator output)"
        try:
            return str(json.loads(f.read_text()).get("provenance", {}).get("ensemble_construction")
                       or "not recorded (older evaluator output)")
        except (json.JSONDecodeError, OSError):
            return "not recorded"

    ca, cb = construction(ra), construction(rb)
    lines = ["Gridded fair CRPS, spread and RMSE **vs the forecast target (not observations)**: diagnostic rows "
             "under rule 34; the headline scores of a read are `obs_points` / `obs_imerg` / `tc_obs` against "
             "observations, with the input and target ensembles as competitor rows.",
             f"Ensemble construction: {label_a} = {ca}; {label_b} = {cb}."]
    for lab, c in ((label_a, ca), (label_b, cb)):
        if is_single_input(c):
            lines.append(f"WARNING: {lab} is a **single-input diffusion diagnostic** (generative draws from one "
                         "input): its mean, spread and CRPS are not those of a model ensemble (one draw per "
                         "input member, 4 Nov 2026 rule) and must not be presented as such.")
    if ca != cb:
        lines.append("WARNING: the two arms were not built the same way; their scores are not comparable.")
    return lines


def _ratio_cell(row: dict) -> str:
    """Corrected spread/RMSE with its bootstrap interval over dates, when the CSV has one."""
    value = _fmt(row.get("spread_skill_ratio_corrected"), 3)
    lo, hi = _fmt(row.get("spread_skill_ratio_corrected_lo95"), 2), _fmt(row.get("spread_skill_ratio_corrected_hi95"), 2)
    return value if "n/a" in (lo, hi) else f"{value} [{lo}, {hi}]"


def part_scores(arms: dict, step: int, domain: str) -> list[str]:
    from eval.evaluators.probabilistic.core.verdict import (
        JUDGED_BANDS, RATIO_TOLERANCE, TIE_SE_MULTIPLE, count_labels,
    )

    run, ref = arms["run"], arms["reference"]
    ra, rb = run["eval"] / "probabilistic", ref["eval"] / "probabilistic"
    lines = ["### 4. Scores", "", *_score_provenance_lines(ra, rb, run["label"], ref["label"]), ""]
    a, b = _calibration(ra, step, domain), _calibration(rb, step, domain)
    if not (a and b):
        # an older evaluator output has only summary_by_lead.csv: the old table, no labels
        sa, sb = _scores(ra, step, domain), _scores(rb, step, domain)
        if not (sa and sb):
            return lines + [f"- Fair CRPS, spread, ensemble-mean RMSE: Not available: "
                            f"{run['status'].get('probabilistic', 'not run')} / {ref['status'].get('probabilistic', 'not run')}"
                            f" (domain {domain})"]
        lines += [f"Domain {domain}, +{step} h; spread = member standard deviation (ddof 1); change = run against "
                  "reference (negative CRPS and RMSE changes are better). Labels of the owner's rule not available: "
                  "the evaluator output predates calibration_by_lead.csv.", "",
                  f"| var | metric | {run['label']} | {ref['label']} | change |", "|---|---|---|---|---|"]
        names = {"fcrps": "fair CRPS", "spread": "spread", "rmse_ens_mean": "ensemble-mean RMSE"}
        for var in sorted({v for v, _ in sa}):
            for m, name in names.items():
                if (var, m) not in sa or (var, m) not in sb:
                    continue
                x, y = float(sa[(var, m)]), float(sb[(var, m)])
                ch = f"{100 * (x - y) / y:+.1f} %" if y else "n/a"
                lines.append(f"| {var} | {name} | {_fmt(x, 4)} | {_fmt(y, 4)} | {ch} |")
        lines += ["", "- Verdict on scores (never outranks a loss in parts 1 or 2): TODO"]
        return lines

    labels = score_labels(a, b, _fcrps_by_date(ra, step, domain), _fcrps_by_date(rb, step, domain))
    m = next(iter(a.values())).get("n_members", "?")
    bands = [bd for bd in SCORE_BANDS if any(k[1] == bd for k in a)]
    band_text = {"full": "full field (every point of the domain minus the box-edge strip)",
                 "full_inner": "full field on the inner points (the points the large and fine parts are scored on)",
                 "large": "large part, above the cut (P_L of the field): reported, not judged",
                 "fine": "fine part, below the cut (field minus P_L)"}
    lines += [f"Domain {domain}, +{step} h, {m} members. Owner's rule 32 v2: a CRPS win is tested on the centre "
              f"(ensemble-mean RMSE better than the reference's) and on the calibration (the corrected spread/RMSE, "
              f"spread/RMSE x sqrt((m+1)/m) from roots of pooled mean squares over points and dates, within "
              f"{RATIO_TOLERANCE:.2f} of 1: 'inside' when its 95 % bootstrap interval over dates lies within "
              f"[{1 - RATIO_TOLERANCE:.2f}, {1 + RATIO_TOLERANCE:.2f}], 'outside' when the whole interval is out, "
              "'undecided' when it crosses an edge). 'better model' needs both; otherwise the label names what "
              "held: 'better centre, calibration outside 0.05' (with whether the ratio is closer to 1 than the "
              "reference's or further), 'better centre, calibration undecided', 'better calibration, not better "
              "centre', 'CRPS win, neither centre nor calibration', 'CRPS win, calibration undecided'. A CRPS loss "
              f"is 'worse CRPS'. 'tie' (harness label, not the owner's rule): CRPS difference within {TIE_SE_MULTIPLE:g} "
              "paired standard errors over the n dates. Change = run against reference (negative is better) with the "
              "paired standard error in brackets; the ratio carries its bootstrap interval in square brackets. The "
              "bands are NOT additive (P_L is a taper): do not add large and fine to get the full field."]
    if "large" in bands:
        lines.append("The large part is reported, not judged: its scales are the input's (what the o320 members "
                     "already carry), so a win or a loss there is not the model's; labels and counts use the full "
                     "field, the full field on the inner points and the fine part.")
    for band in bands:
        lines += ["", f"{band_text.get(band, band)}:", "",
                  f"| var | fair CRPS {run['label']} | {ref['label']} | change (se, n) | RMSE {run['label']} | "
                  f"{ref['label']} | corrected spread/RMSE [95 % CI] {run['label']} | {ref['label']} | label |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for var in sorted({v for v, bd in a if bd == band}):
            key = (var, band)
            if key not in b:
                continue
            x, y = a[key], b[key]
            label, mean, se, n = labels.get(key, ("n/a", float("nan"), float("nan"), 0))
            fy = float(y.get("fcrps_mean") or "nan")
            ch = f"{100 * mean / fy:+.1f} % ({_fmt(se, 4)}, n = {n})" if fy and mean == mean else "n/a"
            lines.append(f"| {var} | {_fmt(x.get('fcrps_mean'), 4)} | {_fmt(fy, 4)} | {ch} | "
                         f"{_fmt(x.get('rmse_ens_mean'), 4)} | {_fmt(y.get('rmse_ens_mean'), 4)} | "
                         f"{_ratio_cell(x)} | {_ratio_cell(y)} | {label} |")
    # the input members' large-scale spread, when the files carry them
    shares = [(var, a[(var, "large")].get("spread_input_share"), b.get((var, "large"), {}).get("spread_input_share"))
              for var in sorted({v for v, bd in a if bd == "large"})
              if _fmt(a[(var, "large")].get("spread_input_share")) != "n/a"]
    if shares:
        lines += ["", "Large-scale spread of the input members over the model's (1 = the model's large-scale spread "
                  "is the input's): " + "; ".join(f"{v} {_fmt(s, 2)} / {_fmt(t, 2)}" for v, s, t in shares)
                  + f" ({run['label']} / {ref['label']})."]
    elif any(bd == "large" for _, bd in a):
        lines += ["", "Input members' spread: not available (the files carry one input member or no x_interp)."]
    ha, hb = _rank_rows(ra, step, domain), _rank_rows(rb, step, domain)
    if ha and hb:
        def outer(r):
            b0, bm = _fmt(r.get("bin_0_fraction"), 3), _fmt(r.get("bin_m_fraction"), 3)
            pair = f"{b0} / {bm}" if "n/a" not in (b0, bm) else f"outer {_fmt(r.get('outer_two_fraction'), 3)}"
            return f"{pair} ({r.get('shape', '')})"
        cells = [f"{var} {outer(ha[var])} against {outer(hb[var])}" for var in sorted(set(ha) & set(hb))]
        first = next(iter(ha.values()))
        flat = _fmt(first.get("bin_expected") or (float(first.get("outer_two_expected") or "nan") / 2.0), 3)
        lines += ["", f"Rank histograms ({int(m) + 1 if str(m).isdigit() else '?'} bins, ties at random), fraction in "
                  f"bin 0 (truth below every member) / bin m (truth above every member), flat {flat} each; a U needs "
                  f"both high, one high is a one-sided bias; {run['label']} against {ref['label']}: " + "; ".join(cells)
                  + f". Figures: `{ra / 'plots' / 'rank_histograms.pdf'}`."]
        drizzle = [(var, ha[var], hb[var]) for var in sorted(set(ha) & set(hb))
                   if _fmt(ha[var].get("false_drizzle_rate")) != "n/a"]
        if drizzle:
            thr = _fmt(drizzle[0][1].get("dry_threshold_mm"), 2)
            lines.append(f"Precipitation dry floor {thr} mm before ranking (members and truth below it are 0, so trace "
                         "rain over a dry truth is a tie). False-drizzle rate (truth dry, every member wet) and "
                         f"missed-rain rate (truth wet, every member dry), {run['label']} against {ref['label']}: "
                         + "; ".join(f"{var} drizzle {_fmt(x.get('false_drizzle_rate'), 3)} against "
                                     f"{_fmt(y.get('false_drizzle_rate'), 3)}, missed {_fmt(x.get('missed_rain_rate'), 3)} "
                                     f"against {_fmt(y.get('missed_rain_rate'), 3)}" for var, x, y in drizzle) + ".")
    # the counts: judged bands only (the large part is reported, not judged)
    counts = count_labels(label for (_, band), (label, *_) in labels.items() if band in JUDGED_BANDS)
    lines += ["", "- Labels: " + (", ".join(f"{n} {name}" for name, n in counts.items()) or "none")
              + ". Realism and spectra (parts 1-2) come first, as usual.",
              "- Verdict on scores (never outranks a loss in parts 1 or 2): TODO"]
    return lines


def compose_read(arms: dict, *, step: int, dates: list[str], shape_box: str, maps: dict,
                 domain: str, weights: str | None, out_dir: Path, commit: str,
                 notes: list[str] | None = None) -> str:
    run, ref = arms["run"], arms["reference"]
    fr, ff = run["facts"], ref["facts"]
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ckpt = fr.get("checkpoint_id", "checkpoint not recorded")
    head = [f"## Run read: {run['label']} ({ckpt}) +{step} h ({today})", "",
            f"Reference: {ref['label']} (`{ref['dir']}`, {ff.get('checkpoint_id', 'checkpoint not recorded')}). "
            f"Instrument: cases {', '.join(dates)} at +{step} h, {fr.get('n_members', '?')} members per case "
            f"(reference {ff.get('n_members', '?')}), {fr.get('n_points', '?')} points per file "
            f"(reference {ff.get('n_points', '?')}). Run: `{run['dir']}`.",
            f"Sampler from the files: run {sampler_line(fr)}; reference {sampler_line(ff)}. "
            f"Weights: {weights or 'TODO: state EMA or raw for both (not recorded in the files)'}.",
            f"Seeds (rule 31): run {seed_line(fr)}; reference {seed_line(ff)}."]
    warnings = seed_warnings(fr, ff, run["label"], ref["label"])
    if fr.get("n_points") != ff.get("n_points"):
        warnings.append("the two runs have different point sets (for example global against Europe box): "
                        "evaluators that pool over the whole file are not on one instrument")
    if fr.get("sampling_config_json") and ff.get("sampling_config_json") \
            and fr["sampling_config_json"] != ff["sampling_config_json"]:
        warnings.append(flow_map_sampler_note(fr["sampling_config_json"], ff["sampling_config_json"])
                        or "the sampler settings recorded in the files differ (never compare unequal samplers)")
    if fr.get("n_members") != ff.get("n_members"):
        warnings.append("the member counts differ")
    for w in warnings:
        head.append(f"WARNING: {w}.")
    for n in notes or []:
        head.append(f"Instrument note: {n.rstrip('.')}.")
    head += [f"Written by `eval.cli judge` (downscaling-tools {commit}); every output is under `{out_dir}`.", ""]
    body = (part_structure(arms, maps, shape_box, step) + [""] + part_spectra(arms) + [""]
            + part_extremes(arms, step) + [""] + part_scores(arms, step, domain))
    return "\n".join(head + body) + "\n"


def run_checker(read_path: Path) -> str | None:
    for root in (os.environ.get("DOCS_ROOT"), str(Path.home() / "dev" / "docs")):
        if root and (Path(root) / "scripts" / "check_run_read.py").exists():
            res = subprocess.run([sys.executable, str(Path(root) / "scripts" / "check_run_read.py"),
                                  str(read_path)], capture_output=True, text=True)
            return (res.stdout + res.stderr).strip()
    return None


# --------------------------------------------------------------------------- command

def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _span(dates) -> str:
    d = sorted(dates)
    return f"{len(d)} dates {d[0]}..{d[-1]}" if d else "no dates"


def run(args: argparse.Namespace, session) -> None:
    run_label, run_dir = parse_label(args.run, "--run")
    ref_label, ref_dir = parse_label(args.reference, "--reference")
    if run_label == ref_label:
        raise SystemExit("--run and --reference need different labels")
    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    step = int(args.step)
    skip = {s.strip() for s in (args.skip or "").split(",") if s.strip()}

    facts = {lab: file_facts(d, step) for lab, d in ((run_label, run_dir), (ref_label, ref_dir))}
    for lab, d in ((run_label, run_dir), (ref_label, ref_dir)):
        if not facts[lab]["n_files"]:
            raise SystemExit(f"judge: no predictions_*_step{step:03d}.nc under {d} ({lab})")
    common = sorted(set(facts[run_label]["dates"]) & set(facts[ref_label]["dates"]))
    if not common:
        # an empty date list means "every file" to the evaluators: each arm would be read on its own dates and the
        # read would look paired when it is not (Codex review 1, usability item 2)
        raise SystemExit(f"judge: {run_label} and {ref_label} share no start date at +{step} h "
                         f"({run_label}: {_span(facts[run_label]['dates'])}; {ref_label}: "
                         f"{_span(facts[ref_label]['dates'])}); a judge read is paired, so it needs common dates")
    dates = [d.strip() for d in args.dates.split(",")] if args.dates else common
    if not set(dates) <= set(common):
        raise SystemExit(f"judge: dates {sorted(set(dates) - set(common))} are not in both directories")
    shape_box = choose_shape_box(args.shape_box, facts[run_label])
    if args.shape_box == "auto" and shape_box != choose_shape_box("auto", facts[ref_label]):
        LOG.warning("judge: the reference does not hold the %s box", shape_box)

    names = [n for n in PROTOCOL_EVALUATORS if n not in skip]
    if "tp" in facts[run_label].get("states", []) and "precip_dist" not in skip:
        names.append("precip_dist")
    if "tp" in facts[run_label].get("states", []) and "tp_maps" not in skip:
        names.append("tp_maps")
    arms = {"member": args.member}
    for role, lab, d in (("run", run_label, run_dir), ("reference", ref_label, ref_dir)):
        lane = lane_for_arm(session.lane_config, step=step, dates=dates, shape_box=shape_box,
                            states=facts[lab].get("states", []), scale_split=not args.no_scale_split)
        arm_out = out_dir / lab
        status = run_evaluators(d, lane, names, arm_out, lab, args.overwrite)
        for n in skip & set(PROTOCOL_EVALUATORS):
            status[n] = "skipped on the command line"
        arms[role] = {"label": lab, "dir": d, "facts": facts[lab], "status": status,
                      "eval": arm_out / "evaluators"}

    maps: dict[str, tuple[list[str], str | None]] = {}
    pair = {run_label: run_dir, ref_label: ref_dir}
    if "zoom_maps" in skip:
        maps["Alps"] = ([], "skipped on the command line")
    else:
        from eval.shared.regions import ALPS

        maps["Alps 43-49 N, 4-16 E"] = draw_maps(pair, out_dir / "zoom_maps", date=args.alps_date, step=step,
                                                 member=args.member, extent=ALPS, tag="alps")
        event, _, sdate = args.storm.partition(":")
        c = storm_centre(run_dir, sdate, step, args.member, event)
        if c is None:
            maps[f"storm {event} {sdate}"] = ([], f"no truth msl minimum for {event} in "
                                                  f"predictions_{sdate}_step{step:03d}.nc of {run_label}")
        else:
            ext = [c[0] - STORM_HALF_DEG, c[0] + STORM_HALF_DEG, c[1] - STORM_HALF_DEG, c[1] + STORM_HALF_DEG]
            maps[f"storm {event} {sdate} (truth centre {c[0]:.1f} N, {c[1]:.1f} E, {c[2]:.0f} hPa)"] = draw_maps(
                pair, out_dir / "zoom_maps", date=sdate, step=step, member=args.member, extent=ext,
                tag=f"storm_{event}")

    text = compose_read(arms, step=step, dates=dates, shape_box=shape_box, maps=maps,
                        domain=args.score_domain, weights=args.weights, out_dir=out_dir,
                        commit=_git_commit(), notes=args.note)
    read_path = out_dir / "read.md"
    read_path.write_text(text)
    (out_dir / "judge_status.json").write_text(json.dumps(
        {"run": arms["run"]["status"], "reference": arms["reference"]["status"],
         "maps": {k: (v[1] or "ok") for k, v in maps.items()}, "shape_box": shape_box, "dates": dates},
        indent=1) + "\n")
    print(f"read written to {read_path}")
    checked = run_checker(read_path)
    print(checked if checked is not None else
          "docs repo not found ($DOCS_ROOT or ~/dev/docs): run "
          f"`python3 scripts/check_run_read.py {read_path}` from the docs root")


COMMANDS = (Command("judge", "pipeline", SUMMARY, register, run, needs_lane=True),)
