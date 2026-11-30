#!/usr/bin/env python3
"""Acceptance test of the inline screen (30 Nov 2026, review item 2 of docs decision_rate s10): the tc_members.csv of
an inline SCREEN-TC row must equal the standard kit's rows of the same export (full row cut to members 1-5, same
dates, members and rule-31 seeds), within a float tolerance. Prints ACCEPT_PASS or ACCEPT_FAIL with the worst column.
Usage: xset_inline_accept.py --inline DIR/tc_members.csv --standard DIR/tc_members.csv [--dates d1,d2] [--atol 1e-3]
Stdlib only."""
import argparse
import csv
import math
import sys

NUM = ("found", "pmin_hpa", "wind_ms", "clat", "clon", "rmw_km")
KEY = ("sid", "date", "lead", "member")


def load(path, dates):
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if int(r["member"]) > 5 or (dates and r["date"] not in dates):
                continue
            out[tuple(r[k] for k in KEY)] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inline", required=True)
    ap.add_argument("--standard", required=True)
    ap.add_argument("--dates", default="")
    ap.add_argument("--atol", type=float, default=1e-3)
    a = ap.parse_args(argv)
    dates = set(d for d in a.dates.split(",") if d)
    i, s = load(a.inline, dates), load(a.standard, dates)
    if not dates:  # an inline screen covers only cyclone dates: cut the standard row to them
        s = {k: v for k, v in s.items() if k[1] in {kk[1] for kk in i}}
    miss = sorted(set(s) ^ set(i))
    worst = (0.0, "", None)
    for k in set(s) & set(i):
        for c in NUM:
            x, y = float(i[k][c] or "nan"), float(s[k][c] or "nan")
            if math.isnan(x) and math.isnan(y):
                continue
            d = abs(x - y) if not (math.isnan(x) or math.isnan(y)) else float("inf")
            if d > worst[0]:
                worst = (d, c, k)
    n = len(set(s) & set(i))
    ok = n > 0 and not miss and worst[0] <= a.atol
    print("{} lines={} unmatched={} worst={:.3g} column={} key={}".format(
        "ACCEPT_PASS" if ok else "ACCEPT_FAIL", n, len(miss), worst[0], worst[1] or "-", worst[2]))
    if miss:
        print("first unmatched keys: {}".format(miss[:5]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
