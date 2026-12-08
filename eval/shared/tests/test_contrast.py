"""eval.shared.contrast / eval.cli contrast: the numbers equal the docs kits' hand-written jk() (mean of per-case
differences with the delete-one-date SE; ratio of sums with the same SE), blocks and case averaging behave, the
long table pivots, and the CLI writes its files."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.shared.contrast import contrast, to_markdown, to_wide, verdict_word

CODE_ROOT = Path(__file__).resolve().parents[3]


def _cases(seed=0, n_dates=12, per_date=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_dates):
        d = f"202309{i + 1:02d}"
        shift = rng.normal()
        for s in range(per_date):
            ref = 10 + shift + rng.normal()
            rows.append({"date": d, "sid": f"s{s}", "lead": 24 if s % 2 else 72, "ENS9": ref,
                         "A": ref - 0.5 + 0.3 * rng.normal(), "B": ref + 0.05 * rng.normal()})
    return pd.DataFrame(rows)


def _kit_jk(c, col):   # verbatim logic of docs support/20261116_extremes_set/tc_lead_gap_check.py
    m = c[col].mean(); ds = c.date.unique(); j = np.array([c[c.date != x][col].mean() for x in ds]); n = len(ds)
    return m, np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum())


def _kit_ratio(a, b):  # verbatim logic of docs support/20261116_gl512_standard_export/scripts/pooled_ladder.py
    n = len(a); r = a.sum() / b.sum() - 1; loo = (a.sum() - a) / (b.sum() - b) - 1
    return 100 * r, 100 * np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum())


def test_diff_equals_the_kit_jk():
    df = _cases()
    tab = contrast(df, ["A", "B"], "ENS9")
    for col in ("A", "B"):
        c = df.assign(d=df[col] - df.ENS9)
        m, se = _kit_jk(c, "d")
        line = tab[tab.row == col].iloc[0]
        assert line.value == pytest.approx(m) and line.se == pytest.approx(se)
        assert line.n_cases == 36 and line.n_units == 12
    a = tab[tab.row == "A"].iloc[0]
    assert a.hi95 < 0 and a.units_won >= 10 and verdict_word(a) == "better"


def test_pct_equals_the_kit_ratio_of_sums():
    df = _cases(per_date=1)
    tab = contrast(df, ["A"], "ENS9", stat="pct")
    r, se = _kit_ratio(df.A.to_numpy(), df.ENS9.to_numpy())
    assert tab.value.iloc[0] == pytest.approx(r) and tab.se.iloc[0] == pytest.approx(se)


def test_by_groups_case_keys_blocks_and_higher_better():
    df = _cases()
    tab = contrast(df, ["A"], "ENS9", by=["lead"])
    assert list(tab.lead) == [24, 72] and tab.n_cases.sum() == 36
    avg = contrast(df, ["A"], "ENS9", case_keys=["date"])          # one case per date
    assert avg.n_cases.iloc[0] == 12 and avg.n_units.iloc[0] == 12
    chain = contrast(df, ["A"], "ENS9", block_rule="chain")        # 12 consecutive days = one chain
    assert chain.n_units.iloc[0] == 1 and np.isnan(chain.se.iloc[0])
    assert verdict_word(chain.iloc[0]).startswith("no SE")
    five = contrast(df, ["A"], "ENS9", block_rule="fixed5")
    assert five.n_units.iloc[0] == 3
    hb = contrast(df, ["A"], "ENS9", higher_better=True)
    assert hb.units_won.iloc[0] == 12 - contrast(df, ["A"], "ENS9").units_won.iloc[0]
    assert verdict_word(hb.iloc[0], higher_better=True) == "worse"
    md = to_markdown(tab, by=["lead"])
    assert "| 24 | A |" in md and "units won" in md
    few = contrast(_cases(n_dates=5), ["A"], "ENS9")
    assert "(only 5 units)" in verdict_word(few.iloc[0])


def test_missing_values_and_errors():
    df = _cases()
    df.loc[0, "A"] = np.nan
    assert contrast(df, ["A"], "ENS9").n_cases.iloc[0] == 35
    with pytest.raises(ValueError, match="not in the table"):
        contrast(df, ["Z"], "ENS9")
    long = df.melt(id_vars=["date", "sid", "lead"], value_vars=["ENS9", "A"], var_name="row", value_name="v")
    with pytest.raises(ValueError, match="duplicate"):
        to_wide(long, "row", "v", ["date", "lead"])
    wide = to_wide(long, "row", "v", ["date", "sid", "lead"])
    assert set(wide.columns) >= {"A", "ENS9"} and len(wide) == 36


def test_cli_long_table_writes_csv_and_md(tmp_path):
    df = _cases()
    long = df.melt(id_vars=["date", "sid", "lead"], value_vars=["ENS9", "A", "B"], var_name="row", value_name="fcrps")
    long["region"] = "all"
    src = tmp_path / "scores.csv"
    long.to_csv(src, index=False)
    r = subprocess.run([sys.executable, "-m", "eval.cli", "contrast", str(src), "--long", "row:fcrps",
                        "--keys", "date,sid,lead,region", "--where", "region == 'all'", "--ref", "ENS9",
                        "--by", "lead", "--out", str(tmp_path / "res" / "c")],
                       capture_output=True, text=True, cwd=CODE_ROOT)
    assert r.returncode == 0, r.stderr
    tab = pd.read_csv(tmp_path / "res" / "c.csv")
    assert set(tab.row) == {"A", "B"} and set(tab.lead) == {24, 72}
    assert "units won" in (tmp_path / "res" / "c.md").read_text()
    bad = subprocess.run([sys.executable, "-m", "eval.cli", "contrast", str(src), "--ref", "ENS9", "--long", "row:fcrps"],
                         capture_output=True, text=True, cwd=CODE_ROOT)
    assert bad.returncode != 0 and "--keys" in bad.stderr


def test_case_keys_pair_before_averaging():
    """Fable review of PR 81: with case_keys the row and the reference were averaged apart (NaN skipped), so a
    case missing the reference at one lead got an unpaired mean. Same values, one missing reference: 0, not +1.5."""
    rows = []
    for i, d in enumerate(["20230801", "20230802", "20230803"]):
        rows.append({"date": d, "sid": "s", "lead": 24, "M": 1.0, "R": 1.0})
        rows.append({"date": d, "sid": "s", "lead": 48, "M": 10.0, "R": np.nan if i == 0 else 10.0})
    tab = contrast(pd.DataFrame(rows), ["M"], "R", case_keys=["sid", "date"])
    assert tab.value.iloc[0] == pytest.approx(0.0) and tab.n_cases.iloc[0] == 3


def test_blocks_are_cut_once_for_the_whole_table():
    """Fable review of PR 81: fixed5 blocks were computed per group after dropna, so a lead missing the first dates
    shifted its blocks. Lead 48 lacks 1-2 July: its units must still be the same 5-day blocks (3 dates + 5 dates)."""
    rows = [{"date": f"202507{d:02d}", "lead": 24, "A": 1.0, "R": 0.0} for d in range(1, 11)]
    rows += [{"date": f"202507{d:02d}", "lead": 48, "A": 1.0, "R": 0.0} for d in range(3, 11)]
    tab = contrast(pd.DataFrame(rows), ["A"], "R", by=["lead"], block_rule="fixed5").set_index("lead")
    assert tab.loc[24, "n_units"] == 2 and tab.loc[48, "n_units"] == 2


def test_cli_wide_table_needs_cols_and_where_errors_are_clean(tmp_path):
    src = tmp_path / "wide.csv"
    _cases().to_csv(src, index=False)
    r = subprocess.run([sys.executable, "-m", "eval.cli", "contrast", str(src), "--ref", "ENS9"],
                       capture_output=True, text=True, cwd=CODE_ROOT)
    assert r.returncode != 0 and "--cols is required" in r.stderr
    r = subprocess.run([sys.executable, "-m", "eval.cli", "contrast", str(src), "--ref", "ENS9", "--cols", "A",
                        "--where", "date >= 20230905"], capture_output=True, text=True, cwd=CODE_ROOT)
    assert r.returncode != 0 and "is text" in r.stderr and "Traceback" not in r.stderr
    r = subprocess.run([sys.executable, "-m", "eval.cli", "contrast", str(src), "--ref", "ENS9", "--cols", "A",
                        "--where", "date >= '20230905'"], capture_output=True, text=True, cwd=CODE_ROOT)
    assert r.returncode == 0, r.stderr


def test_chain_blocks_come_from_each_groups_own_dates():
    """Second Fable review: whole-table chain labels merged lead 24's dates 10 days apart through lead 48's dates."""
    rows = [{"date": d, "lead": 24, "A": float(i), "R": 0.0} for i, d in enumerate(["20250701", "20250711", "20250721"])]
    rows += [{"date": d, "lead": 48, "A": 1.0, "R": 0.0} for d in ("20250706", "20250716")]
    tab = contrast(pd.DataFrame(rows), ["A"], "R", by=["lead"], block_rule="chain").set_index("lead")
    assert tab.loc[24, "n_units"] == 3 and np.isfinite(tab.loc[24, "se"]) and tab.loc[48, "n_units"] == 2


def test_cli_where_that_keeps_nothing_is_an_error(tmp_path):
    src = tmp_path / "wide.csv"
    _cases().to_csv(src, index=False)
    r = subprocess.run([sys.executable, "-m", "eval.cli", "contrast", str(src), "--ref", "ENS9", "--cols", "A",
                        "--where", "date == 20230901"], capture_output=True, text=True, cwd=CODE_ROOT)
    assert r.returncode != 0 and "keeps no line" in r.stderr
    r = subprocess.run([sys.executable, "-m", "eval.cli", "contrast", str(src), "--ref", "ENS9", "--cols", "A",
                        "--where", "nosuchcol > 1"], capture_output=True, text=True, cwd=CODE_ROOT)
    assert r.returncode != 0 and "is text" not in r.stderr and "Traceback" not in r.stderr


def test_chain_blocks_come_from_the_dates_a_pair_really_has():
    """Third Fable review: chain labels were cut before the NaN drop, so a date missing for one column still bridged
    two of its chains (1 and 9 July, 8 days apart, joined through 5 July)."""
    dates = ["20250701", "20250705", "20250709", "20250720", "20250730"]
    rows = [{"date": d, "A": np.nan if d == "20250705" else float(i), "B": float(i), "R": 0.0}
            for i, d in enumerate(dates)]
    tab = contrast(pd.DataFrame(rows), ["A", "B"], "R", block_rule="chain").set_index("row")
    assert tab.loc["A", "n_units"] == 4 and tab.loc["B", "n_units"] == 3


def test_cli_where_hint_only_names_the_unit_column_when_it_is_filtered(tmp_path):
    src = tmp_path / "wide.csv"
    _cases().to_csv(src, index=False)
    r = subprocess.run([sys.executable, "-m", "eval.cli", "contrast", str(src), "--ref", "ENS9", "--cols", "A",
                        "--where", "A > 1e9"], capture_output=True, text=True, cwd=CODE_ROOT)
    assert r.returncode != 0 and "keeps no line" in r.stderr and "is text" not in r.stderr
