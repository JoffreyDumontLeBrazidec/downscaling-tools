"""``eval.cli obs``: observation references for the observation-based evaluators.

    obs fetch     Atos only. Station observations from STVL (2t, 10ff, msl, 12 h and 24 h tp) with the
                  model orography heights and HRES at the stations, for the obs_points evaluator. Run it
                  with the module python3 (``module load python3 vtb ecmwf-toolbox``), not the eval venv.
    obs fetch-tc  Atos only. Tropical cyclone references for the tc_obs evaluator: IBTrACS best-track rows of
                  the configured storms (anemoi zarr; a NOAA IBTrACS CSV too when a local path is given) and
                  the ECMWF operational tracker (HRES and ENS) for the given dates, decoded from MARS BUFR.
    obs fetch-imerg  Atos (or ac6-100) only. IMERG Final V07B 12 h precipitation on the E2 O1280 points for the
                  given dates and leads, one small netCDF file for the obs_imerg evaluator.
    obs score     Any cluster, no lane, no host. Station scores of a predictions directory against a cache: the
                  obs_points evaluator with a preset (lane defaults, or quaver: the conformity-test settings) plus
                  --set KEY=VALUE and --add-region boxes. Same runner and outputs as evaluate --only obs_points.
    obs compare   Any cluster. Paired comparison of two obs_points (or obs_imerg) results (run A minus run B), date by
                  date: mean difference, SE over dates and date wins, as paired_runs.csv, paired_runs.md
                  and figures.

The caches are small directories of CSV files plus a cache_meta.json manifest; copy them to the
cluster that holds the predictions and point the lane block at them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval.cli._common import LOG, Command

SUMMARY = "Fetch observation caches (Atos) and compare two runs against observations."


def _workers_arg(text: str):
    import argparse

    from eval.evaluators.obs_points.runner import parse_workers

    try:
        return parse_workers(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def register(subparsers) -> argparse.ArgumentParser:
    p = subparsers.add_parser("obs", help=SUMMARY, description=__doc__.split("\n\n")[1],
                              formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="obs_cmd", required=True, metavar="<obs command>")

    from eval.evaluators.obs_points.core import fetch as station_fetch
    f = sub.add_parser("fetch", help="Station observation cache from STVL (Atos only).",
                       description=station_fetch.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    station_fetch.add_args(f)

    t = sub.add_parser("fetch-tc", help="Tropical cyclone reference cache: IBTrACS and the ECMWF tracker (Atos only).")
    t.add_argument("--storms", required=True,
                   help="Comma-separated event=IBTrACS-id pairs, event names as in tc_structure (franklin=4648,...).")
    t.add_argument("--dates", required=True, help="Comma-separated YYYYMMDD forecast dates (00 UTC) for the tracker.")
    t.add_argument("--streams", default="oper,enfo", help="Tracker streams (default oper,enfo).")
    t.add_argument("--ibtracs-zarr", default=None, help="anemoi IBTrACS zarr (default: the ai-ml dataset on /ec/ai).")
    t.add_argument("--noaa-csv", default=None, help="Optional local NOAA IBTrACS CSV (adds best-track wind). Never downloaded.")
    t.add_argument("--out", required=True, help="Cache directory (created).")

    ts = sub.add_parser("tc-set", help="Event files and best-track cache for every storm of a period, from a NOAA IBTrACS CSV. "
                              "Only fixes with a position and a pressure count as cases (disturbance-stage rows without pressure are left out).")
    ts.add_argument("--noaa-csv", required=True, help="Local NOAA IBTrACS v04 CSV (last3years or ALL). Never downloaded.")
    ts.add_argument("--dates", required=True, help="Comma-separated YYYYMMDD base dates (00 UTC) of the predictions.")
    ts.add_argument("--leads", default="24,48,72", help="Comma-separated lead times in hours (default 24,48,72).")
    ts.add_argument("--events-dir", default=None, help="Where the event yaml files go (default: eval/config/events).")
    ts.add_argument("--out", required=True, help="Cache directory for best_track.csv (created).")
    ts.add_argument("--margin", type=float, default=4.0, help="Degrees around the fixes for the storm box (default 4).")
    ts.add_argument("--max-pmin", type=float, default=None, help="Keep only storms reaching this pressure (hPa) at a valid time.")
    ts.add_argument("--min-cases", type=int, default=1, help="Drop storms with fewer (date, lead) cases.")

    from eval.evaluators.obs_imerg.core import fetch as imerg_fetch
    i = sub.add_parser("fetch-imerg", help="IMERG 12 h precipitation cut on the E2 points (Atos only).",
                       description=imerg_fetch.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    imerg_fetch.add_args(i)

    from eval.evaluators.obs_points.core import presets
    sc = sub.add_parser("score", help="Station scores of a predictions directory, no lane or host (obs_points).",
                        description=presets.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_argument("--predictions-dir", required=True, help="Directory of predictions_<date>_step<NNN>.nc files.")
    sc.add_argument("--cache", required=True, help="Observation cache directory (written by obs fetch).")
    sc.add_argument("--out", required=True, help="Output directory (the obs_points tables, summary.md, figures).")
    sc.add_argument("--run-label", default=None, help="Label of the model row (default: the predictions folder name).")
    sc.add_argument("--preset", default="lane", choices=sorted(presets.PRESETS),
                    help="lane = the evaluator's defaults; quaver = the conformity-test settings (see above).")
    sc.add_argument("--set", action="append", default=None, metavar="KEY=VALUE", dest="sets",
                    help="One obs_points key, VALUE read as YAML, e.g. --set input_height_column=h_o320_eefh "
                         "--set 'radii=[0]' --set steps=24,48. Repeatable; applied after the preset. Unknown keys "
                         "are refused (the cache comes from --cache). An empty VALUE restores the default, except on "
                         "height_classes, seeps, competitor_ensembles and native_input, which it turns off.")
    sc.add_argument("--add-region", action="append", default=None, metavar="NAME=LAT0,LAT1,LON0,LON1",
                    help="An extra region (bounds included, lon -180..180), added to the regions in force. Repeatable.")
    sc.add_argument("--dates", default=None, help="Comma-separated YYYYMMDD dates to read (default: every file).")
    sc.add_argument("--steps", default=None, help="Comma-separated lead hours to read (default: every file).")
    sc.add_argument("--workers", default=None, metavar="N|auto", type=_workers_arg,
                    help="Score N start dates at a time in separate processes (auto = the CPUs of the Slurm task). "
                         "The tables are the same as with 1; each process holds one file in memory. Default 1 "
                         "(or $EVAL_OBS_WORKERS).")
    sc.add_argument("--overwrite", action="store_true",
                    help="Reuse a non-empty --out: once the new tables are written, its old contents move to "
                         "<out>.replaced-<UTC time>. A failed run leaves --out unchanged.")
    sc.add_argument("--no-plot", action="store_true", help="Tables only, no figures.")
    sc.add_argument("--dry-run", action="store_true", help="Print the resolved obs_points block as JSON and stop.")

    c = sub.add_parser("compare", help="Paired comparison of two obs_points (or obs_imerg) results (A minus B).")
    c.add_argument("--a", default=None, help="Results directory of run A (holds scores_per_date.csv); not needed "
                                             "with --plot-only.")
    c.add_argument("--b", default=None, help="Results directory of run B; not needed with --plot-only.")
    c.add_argument("--label-a", default=None, help="Display label of run A (default: its run_meta.json run_label).")
    c.add_argument("--label-b", default=None, help="Display label of run B.")
    c.add_argument("--row", default="model", help="Row compared (default model; input, truth or hres also work).")
    c.add_argument("--out", required=True, help="Output directory (created).")
    c.add_argument("--plot-only", action="store_true", help="Redraw the figures from an existing paired_runs.csv.")
    return p


def _compare(args) -> None:
    import pandas as pd

    from eval.evaluators.obs_points.core.summary import compare_runs, write_compare_md
    from eval.evaluators.obs_points.plotter import plot_compare

    out = Path(args.out)
    if args.plot_only and not (out / "paired_runs.csv").exists():
        raise SystemExit(f"obs compare --plot-only: no paired_runs.csv in {out}")
    if not args.plot_only and not (args.a and args.b):
        raise SystemExit("obs compare: --a and --b are required unless --plot-only is given")
    out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        a_dir, b_dir = Path(args.a), Path(args.b)
        meta_a = json.loads((a_dir / "run_meta.json").read_text()) if (a_dir / "run_meta.json").exists() else {}
        meta_b = json.loads((b_dir / "run_meta.json").read_text()) if (b_dir / "run_meta.json").exists() else {}
        la = args.label_a or meta_a.get("run_label") or a_dir.parent.parent.name
        lb = args.label_b or meta_b.get("run_label") or b_dir.parent.parent.name
        # round_trip: the exact floats run() wrote, so that a tie between two runs stays a tie
        read = lambda d: pd.read_csv(d / "scores_per_date.csv", dtype={"date": str}, float_precision="round_trip")  # noqa: E731
        tab, checks = compare_runs(read(a_dir), read(b_dir), row=args.row)
        tab.to_csv(out / "paired_runs.csv", index=False)
        meta = {"a": str(a_dir), "b": str(b_dir), "label_a": la, "label_b": lb, "row": args.row, "checks": checks,
                "members": [meta_a.get("members"), meta_b.get("members")],
                "evaluator": meta_a.get("evaluator", "obs_points"), "where": meta_a.get("where", "at stations"),
                "sample_unit": meta_a.get("sample_unit", "stations"),
                "tp_obs_var": meta_a.get("tp_obs_var") or "tp"}
        if (meta_a.get("tp_obs_var") or "tp") != (meta_b.get("tp_obs_var") or "tp"):
            checks["tp_obs_var_differs"] = [meta_a.get("tp_obs_var"), meta_b.get("tp_obs_var")]
        # the region shown: "all" for station runs, else the first region the run configured (obs_imerg)
        order = list(meta_a.get("regions") or meta_a.get("config", {}).get("regions") or [])
        present = set(tab.region) if len(tab) else set()
        meta["region"] = "all" if "all" in present else next((r for r in order if r in present), None)
        (out / "compare_meta.json").write_text(json.dumps(meta, indent=2))
        write_compare_md(tab, meta, out / "paired_runs.md", region=meta["region"])
        for k, v in checks.items():
            print(f"check {k}: {v}")
    meta = json.loads((out / "compare_meta.json").read_text())
    written = plot_compare(out, pd.read_csv(out / "paired_runs.csv"), meta, region=meta.get("region"))
    print(f"wrote {out / 'paired_runs.csv'} and {len(written)} figure files in {out}")


def _score(args) -> Path:
    import datetime as dt
    import os

    import yaml

    from eval.evaluators.obs_points.core.presets import build_config, parse_sets
    from eval.evaluators.obs_points.core.stations import resolve_cache
    from eval.evaluators.obs_points.runner import resolve_config

    def fail(msg, exc=None):
        raise SystemExit(f"obs score: {msg}") from exc

    def listed(text, name):   # --dates / --steps: "a,b"; text that holds no value is refused, not read as "all"
        vals = [v.strip() for v in text.split(",") if v.strip()]
        if not vals:
            fail(f"{name} {text!r} names no value")
        return vals

    def path_of(text, name):   # an empty path would silently mean the current directory
        if not str(text).strip():
            fail(f"{name} is empty")
        try:
            return Path(text).expanduser().resolve()
        except (OSError, RuntimeError) as exc:
            fail(f"{name} {text}: {exc}", exc)

    try:
        cfg = build_config(args.preset, parse_sets(args.sets), args.add_region or (),
                           dates=listed(args.dates, "--dates") if args.dates is not None else None,
                           steps=[int(v) for v in listed(args.steps, "--steps")] if args.steps is not None else None)
        cfg["cache"] = args.cache
        resolved = resolve_config(cfg)     # the --set values resolve_config can check
    except (ValueError, TypeError, AttributeError, OverflowError, yaml.YAMLError) as exc:
        fail(exc, exc)
    pred = path_of(args.predictions_dir, "--predictions-dir")
    set_label = cfg.pop("run_label", None)     # one label for tables and figures (plot() would prefer the --set one)
    label = args.run_label or set_label or pred.name
    if args.dry_run:
        try:
            text = json.dumps({"predictions_dir": str(pred), "out": args.out, "run_label": label,
                               "preset": args.preset, "cache": args.cache, "obs_points": resolved}, indent=2,
                              default=lambda o: list(o) if isinstance(o, (set, tuple, frozenset)) else str(o))
        except (TypeError, ValueError) as exc:
            fail(f"a --set value cannot be shown ({exc}); write keys and dates as quoted text", exc)
        print(text)
        return Path(args.out)

    from eval.discovery.predictions import find_predictions
    from eval.evaluators.obs_points import plot as obs_plot
    from eval.evaluators.obs_points import run as obs_run
    from eval.shared.edge_strip import configured, resolve_box_edge_deg, scan_edge_artefact

    # inputs first: a bad cache or an empty predictions folder must fail before anything is written
    if args.cache is not None:
        path_of(args.cache, "--cache")
    out_dir = path_of(args.out, "--out")
    try:
        cache_dir = resolve_cache(args.cache).resolve()
        picked = [p for p in find_predictions(pred) if (not resolved["dates"] or p.date in resolved["dates"])
                  and (not resolved["steps"] or p.step in resolved["steps"])]
        if not picked:   # the runner's own selection, so the message comes before any work
            fail(f"no prediction file in {pred} matches dates={resolved['dates'] or 'all'} "
                 f"steps={resolved['steps'] or 'all'}")
        # an input lies inside --out when its folder or any of its files (through links) does
        inputs = [("--predictions-dir", pred), ("--cache", cache_dir)]
        inputs += [("--predictions-dir", p.path.resolve()) for p in picked]
        # the cache's files and its own analysis/ folder (obs fetch reuses the GRIBs there); not an --out inside it
        inputs += [("--cache", f.resolve()) for f in cache_dir.iterdir() if f.is_file() or f.name == "analysis"]
        for name, path in inputs:
            if path == out_dir or out_dir in path.parents:
                fail(f"{name} {path} lies inside --out {out_dir}; choose another --out")
        if out_dir.exists() and not out_dir.is_dir():
            fail(f"--out {out_dir} is a file, not a directory")
        out_full = out_dir.exists() and any(out_dir.iterdir())
    except (OSError, RuntimeError, ValueError) as exc:
        fail(exc, exc)
    for what, asked, found in (("date", resolved["dates"], {p.date for p in picked}),
                               ("step", resolved["steps"], {p.step for p in picked})):
        if asked and set(asked) - found:   # checks warn: score what exists, say what was asked and is missing
            LOG.warning("obs score: no prediction file for %s(s) %s in %s", what, sorted(set(asked) - found), pred)
    if out_full and not args.overwrite:
        fail(f"--out {out_dir} is not empty; add --overwrite (the old contents move aside once the new tables "
             "are written)")
    cfg["cache"] = str(cache_dir)     # the resolved directory, whatever --out does later

    # the gate of `evaluate` (docs ablation note s21): with the box-edge strip off (box_edge_deg <= 0, e.g. the
    # quaver preset) a regional run whose predictions carry the slot-head edge artefact is refused
    allow = os.environ.get("EVAL_ALLOW_EDGE_ARTEFACT", "") == "1"
    strip = resolve_box_edge_deg(cfg)
    edge = {"box_edge_deg": strip, "allowed_by_env": allow, "scan": None}
    if strip <= 0.0:
        try:
            edge["scan"] = scan_edge_artefact(pred)
        except Exception as exc:  # noqa: BLE001 - as evaluate: a scan failure must not block the run
            LOG.warning("edge-artefact scan failed (non-fatal): %s", exc)
            edge["scan"] = {"checked": 0, "artefact": False, "detail": f"scan failed: {exc}"}
        if edge["scan"].get("artefact") and not allow:
            raise SystemExit(f"obs score: box-edge artefact in {pred} ({edge['scan'].get('detail')}) and "
                             f"box_edge_deg = {strip:g}: edge stations would be contaminated. Use --set "
                             "box_edge_deg=1, or EVAL_ALLOW_EDGE_ARTEFACT=1 to score anyway.")
        if edge["scan"].get("artefact"):
            LOG.warning("obs score: box-edge artefact in %s; EVAL_ALLOW_EDGE_ARTEFACT=1, so edge stations are "
                        "CONTAMINATED", pred)

    # score into a sibling temporary folder; --out changes only once everything is written. The --out directory itself
    # is kept (a shell inside it, its mode and group stay): its old entries move to <out>.replaced-<UTC time>/ and the
    # new ones move in. A failure leaves --out as it was and the partial folder beside it, never deleted (house rule)
    import tempfile

    stamp = f"{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}"
    try:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.obs-score-{stamp}-", dir=out_dir.parent))
    except OSError as exc:
        raise SystemExit(f"obs score: cannot create the work folder beside --out in {out_dir.parent} ({exc}); "
                         "the run scores there and moves the tables into --out on success") from exc
    try:
        with configured(cfg):
            obs_run(pred, {}, cfg, output_dir=work, overwrite=False, run_label=label, workers=args.workers)
            meta_path = work / "run_meta.json"
            if meta_path.exists():   # how this table was made, next to the evaluator's own provenance
                meta = json.loads(meta_path.read_text())
                meta["obs_score"] = {"preset": args.preset, "sets": list(args.sets or []),
                                     "add_region": list(args.add_region or []), "cache": str(cache_dir), "edge": edge}
                meta_path.write_text(json.dumps(meta, indent=2, default=str))
            if not args.no_plot:
                obs_plot(work, {}, cfg, output_dir=work)
    except KeyboardInterrupt:
        print(f"obs score: interrupted; --out {out_dir} is unchanged, partial output in {work}", file=sys.stderr)
        raise
    except Exception as exc:  # noqa: BLE001 - report, keep --out untouched
        raise SystemExit(f"obs score: scoring failed ({type(exc).__name__}: {exc}); --out {out_dir} is unchanged, "
                         f"partial output in {work}") from exc
    moves, aside = [], None     # every rename done, so a failure midway can put everything back
    try:
        out_dir.mkdir(exist_ok=True)
        old = sorted(out_dir.iterdir())
        if old and not args.overwrite:   # filled by someone else while this run scored
            raise SystemExit(f"obs score: --out {out_dir} was filled during the run; the new tables are in {work}")
        if old:
            aside = out_dir.with_name(f"{out_dir.name}.replaced-{stamp}")
            n = 1
            while aside.exists():
                n += 1
                aside = out_dir.with_name(f"{out_dir.name}.replaced-{stamp}-{n}")
            aside.mkdir()
            for entry in old:
                entry.rename(aside / entry.name)
                moves.append((entry, aside / entry.name))
        for entry in sorted(work.iterdir()):
            entry.rename(out_dir / entry.name)
            moves.append((entry, out_dir / entry.name))
    except OSError as exc:
        undone = []
        for src, dst in reversed(moves):     # best effort: --out back as it was, the new tables back in work
            if src.exists() or src.is_symlink():     # never rename over an entry still in place
                undone.append(f"{dst} (its old place {src} is taken)")
                continue
            try:
                dst.rename(src)
            except OSError as back:
                undone.append(f"{dst} ({back})")
        if aside is not None and not undone:
            try:
                aside.rmdir()                 # the empty folder this run made
            except OSError:
                pass
        if not undone:
            fail(f"the tables are complete in {work} but could not be moved into {out_dir} ({exc}); --out is as "
                 "it was", exc)
        fail(f"moving the tables from {work} into {out_dir} failed ({exc}) and could not be fully undone: "
             f"{'; '.join(undone)}. Entries are split between {out_dir}, {work} and {aside}", exc)
    if aside is not None:
        print(f"obs score: the previous contents of {out_dir} moved to {aside}")
    try:
        work.rmdir()     # the empty temporary folder this run made
    except OSError:
        pass
    print(f"obs score: wrote {out_dir} (preset {args.preset})")
    return out_dir


def run(args: argparse.Namespace) -> None:
    if args.obs_cmd == "score":
        _score(args)
        return
    if args.obs_cmd == "fetch":
        from eval.evaluators.obs_points.core.fetch import run_from_args
        out = run_from_args(args)
        print(f"station observation cache written: {out}")
    elif args.obs_cmd == "fetch-tc":
        from eval.evaluators.obs_points.core.fetch import require_atos
        from eval.evaluators.tc_obs.core.reference import IBTRACS_ZARR, fetch_tc
        require_atos("obs fetch-tc")
        storms = dict(kv.split("=") for kv in args.storms.split(","))
        out = fetch_tc({k.strip().lower(): int(v) for k, v in storms.items()}, args.dates.split(","), args.out,
                       zarr_path=args.ibtracs_zarr or IBTRACS_ZARR, noaa_csv=args.noaa_csv,
                       streams=tuple(args.streams.split(",")))
        print(f"tropical cyclone reference cache written: {out}")
    elif args.obs_cmd == "tc-set":
        from eval.config import loader
        from eval.evaluators.tc_obs.core.reference import build_tc_set
        events_dir = args.events_dir or (loader._CONFIG_DIR / "events")
        table = build_tc_set(args.noaa_csv, args.dates.split(","), [int(v) for v in args.leads.split(",")],
                             events_dir, args.out, margin_deg=args.margin, max_pmin_hpa=args.max_pmin,
                             min_cases=args.min_cases)
        print(table.to_string(index=False))
        print(f"{len(table)} events ({int(table.cases.sum()) if len(table) else 0} cases) written: "
              f"{events_dir}, cache {args.out}")
    elif args.obs_cmd == "fetch-imerg":
        from eval.evaluators.obs_imerg.core.fetch import run_from_args as imerg_run
        print(f"IMERG cut written: {imerg_run(args)}")
    elif args.obs_cmd == "compare":
        _compare(args)


COMMANDS = (Command("obs", "observations", SUMMARY, register, run),)
