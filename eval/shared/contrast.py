"""Paired contrasts of rows against a reference on a per-case table, with a delete-one-block jackknife SE.

Before 8 Dec 2026 about 30 docs kits each carried their own one-line ``jk()``: the mean of per-case differences
(model minus reference) with the delete-one-date SE, or 100 x (sum a / sum b - 1) with the same SE, printed as
``-0.81(0.13)``. This module is that computation once, on top of ``eval.verdict.stats`` (blocks, jackknife,
Student t), and it always reports the sample: cases, units (independent blocks of dates), units won, the 95 %
interval and the minimum detectable effect. Lower is better unless ``higher_better``.

Statistics
  diff  mean over cases of (row - ref). Jackknife unit = a block of dates: a case's unit is the block of its date.
  pct   100 x (sum over cases of row / sum of ref - 1), the relative change of a total (fair CRPS, error sums).
Units won: units whose mean difference (diff) or ratio of sums (pct) is better than the reference.
Block rules (eval.verdict.stats.blocks): date (each date its own unit, the kits' rule), chain (start dates 5
days or less apart form one unit, XSET-1), fixed5 (consecutive 5-day blocks, the MI month sets).
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from eval.verdict.stats import blocks, interval, jackknife, mde

FEW_UNITS = 10


def to_wide(df, row_col: str, value_col: str, keys: Sequence[str]):
    """A long table (one line per case and row) as one column per row, indexed by the case keys. Duplicate
    (case, row) lines are an error, never averaged silently."""
    missing = [c for c in dict.fromkeys([*keys, row_col, value_col]) if c not in df.columns]
    if missing:  # a pandas KeyError traceback before 19 Dec 2026 (Codex review 1, usability item 6)
        raise ValueError(f"column(s) {missing} not in the table; columns are {list(df.columns)}")
    dup = df.duplicated(list(keys) + [row_col])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate (case, row) lines for keys {list(keys)} + {row_col}; "
                         "add the missing key columns (lead, region, var ...) or filter with --where")
    return df.pivot(index=list(keys), columns=row_col, values=value_col).reset_index()


def contrast(df, cols: Iterable[str], ref: str, *, unit_col: str = "date", block_rule: str = "date",
             stat: str = "diff", by: Sequence[str] = (), case_keys: Sequence[str] = (),
             higher_better: bool = False):
    """One line per (group of ``by``, column of ``cols``) against ``ref``.

    ``case_keys``: average the lines of the same case (e.g. sid, date: the members or leads of one storm date)
    so that a case is one line, after dropping the lines where the column or the reference is missing (pairs
    first, then the mean). Block labels: fixed5 and date from every date of the table, chain from the dates of each pair. ``n_cases`` says how many entered."""
    import pandas as pd

    if stat not in ("diff", "pct"):
        raise ValueError(f"stat must be diff or pct, not {stat!r}")
    cols = [c for c in cols if c != ref]
    need = [unit_col, ref, *cols, *by, *case_keys]
    missing = [c for c in dict.fromkeys(need) if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in the table: {missing}; it has {list(df.columns)}")
    d = df.copy()
    d[unit_col] = d[unit_col].astype(str)
    # block labels: fixed5 and date from the whole table (calendar blocks, the same for every group and column);
    # chain from the dates each (group, column) pair really has, after the NaN drop
    lab_all = None if block_rule == "chain" else blocks(d[unit_col].unique(), block_rule)
    sign = -1.0 if higher_better else 1.0
    out = []
    groups = d.groupby(list(by), dropna=False, sort=True) if by else [((), d)]
    for gkey, g in groups:
        gkey = gkey if isinstance(gkey, tuple) else (gkey,)
        for col in cols:
            # pair first, then average: a case keeps only the lines where both the row and the reference exist
            c = g[list(dict.fromkeys([unit_col, *case_keys, col, ref]))].dropna(subset=[col, ref])
            if case_keys and len(c):
                keys = list(dict.fromkeys([*case_keys, unit_col]))
                c = c.groupby(keys, dropna=False)[[col, ref]].mean().reset_index()
            line = dict(zip(by, gkey))
            line.update({"row": col, "ref": ref, "stat": stat, "n_cases": int(len(c))})
            if not len(c):
                out.append({**line, "value": np.nan, "se": np.nan, "lo95": np.nan, "hi95": np.nan, "n_units": 0,
                            "units_won": 0, "mde": np.nan})
                continue
            # chain: the chains of the dates this pair really has (a date missing here must not bridge two)
            lab = lab_all if lab_all is not None else blocks(c[unit_col].unique(), block_rule)
            u = c[unit_col].map(lab).to_numpy()
            ulist = sorted(set(u))
            idx = np.array([ulist.index(x) for x in u])
            a, b = c[col].to_numpy(float), c[ref].to_numpy(float)
            if stat == "diff":
                s_d = np.bincount(idx, a - b, len(ulist))
                s_n = np.bincount(idx, minlength=len(ulist)).astype(float)
                value, se = jackknife(lambda k: s_d[k].sum() / s_n[k].sum(), len(ulist))
                per_unit = s_d / s_n
                won = int((sign * per_unit < 0).sum())
            else:
                s_a, s_b = np.bincount(idx, a, len(ulist)), np.bincount(idx, b, len(ulist))
                value, se = jackknife(lambda k: 100.0 * (s_a[k].sum() / s_b[k].sum() - 1.0)
                                      if s_b[k].sum() != 0 else np.nan, len(ulist))
                with np.errstate(divide="ignore", invalid="ignore"):
                    won = int((sign * (s_a / s_b - 1.0) < 0).sum())
            lo, hi = interval(value, se, len(ulist))
            out.append({**line, "value": value, "se": se, "lo95": lo, "hi95": hi, "n_units": len(ulist),
                        "units_won": won, "mde": mde(se, len(ulist))})
    return pd.DataFrame(out)


def verdict_word(line, higher_better: bool = False) -> str:
    """better / worse beyond the 95 % interval, else 'inside noise'; 'too few units' below FEW_UNITS."""
    if line["n_units"] < 3 or not np.isfinite(line["lo95"]):
        return "no SE (fewer than 3 units)"
    better = line["hi95"] < 0 if not higher_better else line["lo95"] > 0
    worse = line["lo95"] > 0 if not higher_better else line["hi95"] < 0
    word = "better" if better else "worse" if worse else "inside noise"
    return word + (f" (only {line['n_units']} units)" if line["n_units"] < FEW_UNITS else "")


def to_markdown(tab, *, by: Sequence[str] = (), digits: int = 3, higher_better: bool = False, title: str = "") -> str:
    unit = "%" if len(tab) and tab.stat.iloc[0] == "pct" else ""
    head = [*by, "row", f"vs {tab.ref.iloc[0] if len(tab) else 'ref'}", "SE", "95 % interval", "cases", "units",
            "units won", "MDE", "reading"]
    lines = ([f"{title}", ""] if title else []) + ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    f = f"{{:+.{digits}g}}"
    for _, r in tab.iterrows():
        cells = [str(r[k]) for k in by] + [
            str(r["row"]), (f.format(r["value"]) + unit) if np.isfinite(r["value"]) else "n/a",
            f"{r['se']:.{digits}g}" if np.isfinite(r["se"]) else "n/a",
            f"[{f.format(r['lo95'])}, {f.format(r['hi95'])}]" if np.isfinite(r["lo95"]) else "n/a",
            str(r["n_cases"]), str(r["n_units"]), f"{r['units_won']}/{r['n_units']}",
            f"{r['mde']:.{digits}g}" if np.isfinite(r["mde"]) else "n/a", verdict_word(r, higher_better)]
        lines.append("| " + " | ".join(cells) + " |")
    better = "higher" if higher_better else "lower"
    lines += ["", f"{better} is better; SE = delete-one-unit jackknife; interval = value +- t(0.975, units - 1) x SE; "
                  "MDE = (t0.975 + t0.80) x SE; units won = units where the row beats the reference."]
    return "\n".join(lines)
