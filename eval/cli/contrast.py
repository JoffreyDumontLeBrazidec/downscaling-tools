"""``eval.cli contrast``: paired contrasts of rows against a reference on a per-case CSV.

Wide table (one column per row, e.g. the TC lead tables: sid, date, lead, ENS9, INPUT, FS242):
    python -m eval.cli contrast cases.csv --ref ENS9 --cols FS242,GL512 --by lead --case-keys sid,date
Long table (one line per case and row, e.g. obs_points scores_per_date.csv after --where):
    python -m eval.cli contrast scores_per_date.csv --long row:fcrps --keys date,lead,region,var,variant,radius_km \\
        --where "region == 'all' and radius_km == 0" --ref input --cols model --by var,lead --stat pct

Prints a markdown table (value, SE, 95 % interval, cases, units, units won, MDE, a reading) and writes
<out>.csv and <out>.md with --out. Needs no lane or host. Two obs_points runs are compared with ``obs compare``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from eval.cli._common import Command

SUMMARY = "Paired contrasts against a reference on a per-case CSV, with a date-block jackknife SE and the sample."


def _csv(raw: str | None) -> list[str]:
    return [t.strip() for t in (raw or "").split(",") if t.strip()]


def register(subparsers) -> argparse.ArgumentParser:
    from eval.shared import contrast as core

    p = subparsers.add_parser("contrast", help=SUMMARY, description=__doc__ + "\n" + core.__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", help="CSV file, one line per case (wide) or per case and row (with --long).")
    p.add_argument("--ref", required=True, help="Reference row (column in a wide table, row value with --long).")
    p.add_argument("--cols", default=None,
                   help="Rows compared with the reference. Required for a wide table; with --long the default is "
                        "every row value but the reference.")
    p.add_argument("--long", default=None, metavar="ROWCOL:VALUECOL",
                   help="The table is long: pivot ROWCOL into columns of VALUECOL (needs --keys).")
    p.add_argument("--keys", default=None, help="With --long: the columns that identify one case.")
    p.add_argument("--unit", default="date", help="Column holding the date of a case (default date).")
    p.add_argument("--blocks", default="date", choices=("date", "chain", "fixed5"),
                   help="Jackknife unit: each date (default), chains of dates 5 days apart, or 5-day blocks.")
    p.add_argument("--stat", default="diff", choices=("diff", "pct"),
                   help="diff: mean of row - ref; pct: 100 x (sum row / sum ref - 1).")
    p.add_argument("--by", default=None, help="Comma-separated group columns, one table block each (e.g. lead).")
    p.add_argument("--case-keys", default=None,
                   help="Average lines sharing these columns (plus --by and the unit) into one case first.")
    p.add_argument("--where", default=None, help="pandas query applied first, e.g. \"region == 'all'\".")
    p.add_argument("--higher-better", action="store_true", help="Higher values are better (default: lower).")
    p.add_argument("--digits", type=int, default=3, help="Significant digits in the markdown table (default 3).")
    p.add_argument("--out", default=None, help="Write <out>.csv and <out>.md.")
    return p


def run(args: argparse.Namespace) -> None:
    import pandas as pd

    from eval.shared import contrast as core

    df = pd.read_csv(args.table, dtype={args.unit: str}, float_precision="round_trip")
    try:
        if args.where:
            try:
                df = df.query(args.where)
            except Exception as exc:  # noqa: BLE001 - any pandas query error is a usage error here
                hint = (f" (the --unit column {args.unit!r} is text: compare it with quoted values, e.g. "
                        f"\"{args.unit} >= '20250701'\")") if isinstance(exc, TypeError) else ""
                raise ValueError(f"--where {args.where!r} failed: {exc}{hint}") from exc
            if df.empty:
                hint = (f" (the --unit column {args.unit!r} is text: quote dates, e.g. \"{args.unit} == '20250701'\")"
                        if args.unit in args.where else "")
                raise ValueError(f"--where {args.where!r} keeps no line{hint}")
        if args.long:
            row_col, _, value_col = args.long.partition(":")
            keys = _csv(args.keys)
            if not (row_col and value_col and keys):
                raise ValueError("--long needs ROWCOL:VALUECOL and --keys")
            df = core.to_wide(df, row_col, value_col, keys)
        by = _csv(args.by)
        cols = _csv(args.cols)
        if not cols and args.long:
            skip = {args.ref, args.unit, *by, *_csv(args.case_keys), *_csv(args.keys)}
            cols = [c for c in df.columns if c not in skip]
        if not cols:
            raise ValueError("--cols is required for a wide table (a guess would also compare key columns such as lead)")
        tab = core.contrast(df, cols, args.ref, unit_col=args.unit, block_rule=args.blocks, stat=args.stat, by=by,
                            case_keys=_csv(args.case_keys), higher_better=args.higher_better)
    except ValueError as exc:
        raise SystemExit(f"contrast: {exc}") from exc
    md = core.to_markdown(tab, by=by, digits=args.digits, higher_better=args.higher_better,
                          title=f"Contrast of {Path(args.table).name}" + (f" where {args.where}" if args.where else ""))
    print(md)
    if args.out:
        csv_path, md_path = Path(f"{args.out}.csv"), Path(f"{args.out}.md")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(csv_path, index=False)
        md_path.write_text(md + "\n")
        print(f"\nwrote {csv_path} and {md_path}")


COMMANDS = (Command("contrast", "comparison", SUMMARY, register, run),)
