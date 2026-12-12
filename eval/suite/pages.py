"""The suite pages drawn from data (the others are eval.cli figures pasted together, see ``runner``).

House roles everywhere: target black, input blue dashed, first model red, further models in
``eval.plotting.roles.sequence_style`` colours.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

TARGET = "Target"

COPIED_TARGET_NOTE = ("target omitted: it is the same field in every member (one forecast copied into each member slot), "
                      "not an ensemble; pass the real ensemble (e.g. the 9 km ENS) as its own run")


def target_is_copied(run_dir: Path, var_hint: str = "tp") -> bool:
    """True when the ``y`` (target) of a predictions file is one field copied into every ensemble member.

    Owner rule (2 Dec 2026): a model ensemble is compared with a real ensemble, never with a single forecast
    (e.g. the 9 km control) repeated once per member. Pages that pool every member refuse such a target.
    """
    import xarray as xr

    files = sorted(Path(run_dir).glob("predictions_*.nc"))
    if not files:
        return False
    with xr.open_dataset(files[0]) as ds:
        if "y" not in ds:
            return False
        n_pred = int(ds["y_pred"].sizes.get("ensemble_member", 1)) if "y_pred" in ds else 1
        y = ds["y"]
        if "ensemble_member" not in y.dims:
            return n_pred > 1
        if y.sizes["ensemble_member"] < 2:
            return n_pred > 1
        first = np.asarray(y.isel(ensemble_member=0).values)
        return all(np.array_equal(first, np.asarray(y.isel(ensemble_member=k).values), equal_nan=True)
                   for k in range(1, y.sizes["ensemble_member"]))


def tc_truth_is_copied(truth_rows) -> bool:
    """True when every storm case's target members carry identical pressure and wind (one field copied per member)."""
    cols = [c for c in ("pmin_hpa", "maxwind300_ms") if c in truth_rows]
    if not len(truth_rows) or not cols or "member" not in truth_rows:
        return False
    g = truth_rows.groupby(["event", "date", "lead"])
    multi = g.size() > 1
    if not multi.any():
        return False
    uniq = g[cols].nunique(dropna=False).max(axis=1)
    return bool((uniq[multi] <= 1).all())


def truth_row_is_copied(summary) -> bool:
    """True when a station summary's target ("truth") row has several members but zero spread at every lead.

    That is one forecast (e.g. the 9 km control) copied into every member slot, not an ensemble (owner rule
    2 Dec 2026). Its fair CRPS reduces to the error of a single forecast and its spread is zero, so page 06 drops it.
    """
    if "row" not in summary or "spread" not in summary:
        return False
    t = summary[summary.row == "truth"]
    if not len(t) or t.spread.isna().all():
        return False
    many = t.get("members", None)
    if many is not None and many.max() <= 1:
        return False  # a single field labelled as such; scores_page already omits its spread
    return bool((t.spread.fillna(0).abs() < 1e-9).all())


def model_style(i: int, **kw) -> dict:
    from eval.plotting import role_style
    from eval.plotting.roles import sequence_style

    return role_style("model", **kw) if i == 0 else sequence_style(i - 1, **kw)


# ---------------------------------------------------------------- 01-02 spectra

def spectra_page(reads: dict[str, Path], out_stem: Path, *, step: int, box: str | None,
                 res_note: str = "") -> list[Path]:
    """One spectra grid: target and input from the first read, one model curve per read (box_spectra bins.csv)."""
    from eval.evaluators.box_spectra.plotter import grid_panels, input_limit_marks, target_limit_marks
    from eval.evaluators.box_spectra.runner import read_bins
    from eval.plotting.spectra_grid import Curve, plot_spectra_grid

    panels: dict[str, list] = {}
    draws = []
    for i, (label, res) in enumerate(reads.items()):
        rows = [r for r in read_bins(Path(res) / "bins.csv") if r["scope"] == "all"]
        if not rows:
            continue
        draws.append(f"{label} {rows[0]['n_draws']} draws")
        for var, curves in grid_panels(rows).items():
            truth, inp, model = curves
            if var not in panels:
                panels[var] = [Curve(TARGET, truth.wavenumber, truth.amplitude, role="truth"),
                               Curve("Input", inp.wavenumber, inp.amplitude, role="input")]
            panels[var].append(Curve(label, model.wavenumber, model.amplitude, role="model",
                                     style=model_style(i, linewidth=1.5)))
    if not panels:
        return []
    title = f"Spectra +{step} h{f', box {box}' if box else ''}{res_note}: target, input and model ({'; '.join(draws)})"
    foot = ("Box FFT amplitude per wavelength bin, placed at total wavenumber 40030 km / wavelength; ratio = amplitude "
            "/ target amplitude. Target and input curves are those of the first run's files.")
    first = next(iter(reads.values()))
    marks = input_limit_marks(first) + target_limit_marks(first)   # input T1279 31 km, target T2559 16 km on 4 km
    return plot_spectra_grid(panels, out_stem, title=title, footnote=foot, marks=marks)


# ---------------------------------------------------------------- 06 scores at stations

SCORE_ROWS = (("fcrps", "Fair CRPS ({unit})"), ("spread", "Spread ({unit})"),
              ("ssr_corrected", "Spread / skill, corrected"))


def scores_page(obs: dict[str, Path], out_stem: Path, *, variables, region: str = "all") -> list[Path]:
    """Fair CRPS, spread and spread/skill by lead at stations, one column per variable, every run on one page.

    The input and target rows come from the first run's obs_points read (they are the same files' input and
    target); each run adds its model row.
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    from eval.evaluators.obs_points.core.summary import var_unit
    from eval.evaluators.obs_points.plotter import VAR_TITLE
    from eval.plotting import eval_style, role_style, save_figure

    import json

    tabs = {}
    first_dir = Path(next(iter(obs.values())))
    meta = json.loads((first_dir / "run_meta.json").read_text()) if (first_dir / "run_meta.json").exists() else {}
    for label, d in obs.items():
        s = pd.read_csv(Path(d) / "summary.csv")
        tabs[label] = s[(s.region == region) & (s.radius_km == 0)]
    first = next(iter(tabs))
    target_note = ""
    if truth_row_is_copied(tabs[first]):
        tabs[first] = tabs[first][tabs[first].row != "truth"]   # refused: a copied single forecast is not an ensemble
        target_note = " " + COPIED_TARGET_NOTE[0].upper() + COPIED_TARGET_NOTE[1:] + "."
    cols = []
    for var, variant in variables:
        s = tabs[first]
        if not len(s[(s["var"] == var) & (s.variant == variant)]):
            variant = "raw"
        if len(s[(s["var"] == var) & (s.variant == variant)]):
            cols.append((var, variant))
    if not cols:
        return []
    with eval_style():
        fig, axes = plt.subplots(len(SCORE_ROWS), len(cols), figsize=(4.6 * len(cols), 3.0 * len(SCORE_ROWS)),
                                 squeeze=False, sharex=True)
        for j, (var, variant) in enumerate(cols):
            unit = var_unit(var, meta)
            info = ""
            for i, (key, ylabel) in enumerate(SCORE_ROWS):
                ax = axes[i, j]
                series = [(lab, "model", model_style(k)) for k, lab in enumerate(tabs)]
                series += [(first, "input", role_style("input")), (first, "truth", role_style("truth"))]
                for lab, row, st in series:
                    s = tabs[lab]
                    q = s[(s["var"] == var) & (s.variant == variant) & (s.row == row)].sort_values("lead")
                    if not len(q) or key not in q or q[key].isna().all():
                        continue
                    if key != "fcrps" and row != "model" and q.get("members", pd.Series([2])).max() <= 1:
                        continue  # a single field has no spread
                    name = {"model": lab, "input": "Input", "truth": TARGET}[row]
                    x, m = q.lead.to_numpy(float), q[key].to_numpy(float)
                    ax.plot(x, m, marker="o" if row == "model" else "s", label=name, **st)
                    se = f"{key}_se"
                    if se in q and q[se].notna().any():
                        ax.fill_between(x, m - q[se], m + q[se], color=st["color"], alpha=0.15, lw=0)
                    if row == "model" and lab == first and key == "fcrps":
                        info = f"{int(q.dates.max())} dates, ~{q.mean_n.mean():.0f} stations per date"
                if key == "ssr_corrected":
                    ax.axhline(1.0, color="#0b0b0b", lw=1, ls="--")
                if i == 0:
                    ax.set_title(f"{VAR_TITLE.get(var, var)} ({variant})\n{info}", fontsize=10)
                ax.set_ylabel(ylabel.format(unit=unit), fontsize=9)
                if i == len(SCORE_ROWS) - 1:
                    leads = sorted(set(tabs[first].lead))
                    ax.set_xticks(leads)
                    ax.set_xticklabels([f"+{int(l)}" for l in leads])
                    ax.set_xlabel("Lead time (h)")
        h, lab = [], []
        for ax in axes.ravel():
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in lab:
                    h.append(hh)
                    lab.append(ll)
        fig.legend(h, lab, loc="upper center", ncol=min(6, len(lab)), bbox_to_anchor=(0.5, 0.97))
        fig.suptitle(f"Scores against station observations, region {region}", fontweight="bold")
        fig.text(0.01, 0.0, "Mean over dates of the per-date mean over stations; bands are one standard error over "
                 "dates. Model rows: one draw per input member. Input and target rows from the first run's read." + target_note,
                 fontsize=8.5, color="#52514e", ha="left", va="top")
        fig.tight_layout(rect=(0, 0.02, 1, 0.92))
        return save_figure(fig, out_stem, close=True)


# ---------------------------------------------------------------- 08 tp distribution

def tp_distribution_page(runs: dict[str, Path], out_stem: Path, *, steps, box_edge_deg=None) -> tuple[list[Path], dict]:
    """tp PDF pooled over every member and the given leads: model(s) against input and target."""
    import matplotlib.pyplot as plt

    from eval.evaluators.precip_dist.core.tp_histogram_comparison import (
        StreamingDist, _plot_density, accumulate_tp_by_step)
    from eval.plotting import eval_style, role_style, save_figure
    from eval.plotting.labels import pdf_label

    def pooled(step_data, key):
        tot = StreamingDist()
        for s in steps:
            if s in step_data:
                tot = tot.merged(step_data[s][key])
        return tot

    dists, info = {}, {}
    for i, (label, d) in enumerate(runs.items()):
        sd = accumulate_tp_by_step(Path(d), ensemble_member_indices="all", info=(meta := {}),
                                   box_edge_deg=box_edge_deg)
        info[label] = meta
        dists[label] = pooled(sd, "pred")
        if i == 0:
            dists["__input"], dists["__truth"] = pooled(sd, "input"), pooled(sd, "truth")
            if target_is_copied(Path(d)):
                dists["__truth"] = StreamingDist()   # refused: a copied single forecast is not an ensemble
                meta["target"] = COPIED_TARGET_NOTE
    ref = dists["__truth"] if not dists["__truth"].empty else next(iter(dists.values()))
    q995 = ref.quantile(99.5)
    # Wet tail runs to the largest value of any curve (owner 2 Dec 2026: "why do we stop at 90mm?"); the 99.95th
    # percentile used before hid the top 0.05 % of values, the heavy-rain tail the page is read for.
    xmax = max([5.0] + [min(v.max, float(v.EDGES[-1])) for v in dists.values() if not v.empty])
    np.savez_compressed(f"{out_stem}_counts.npz", edges=StreamingDist.EDGES,
                        **{f"counts_{k.strip('_')}": v.counts for k, v in dists.items() if not v.empty},
                        **{f"n_{k.strip('_')}": v.n for k, v in dists.items() if not v.empty},
                        **{f"max_{k.strip('_')}": v.max for k, v in dists.items() if not v.empty})
    with eval_style():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        for ax, title, xlim in ((axes[0], "Overall distribution", (0.0, max(2.0, q995))),
                                (axes[1], "Wet tail", (max(0.25, q995 * 0.15), xmax))):
            for key, name, st in (("__truth", TARGET, role_style("truth", linewidth=1.8)),
                                  ("__input", "Input", role_style("input", linewidth=1.8))):
                if not dists[key].empty:
                    st = dict(st)
                    _plot_density(ax, dists[key], f"{name} (n = {dists[key].n:,})", st.pop("color"), xlim=xlim,
                                  log=True, **st)
            for i, label in enumerate(runs):
                st = model_style(i, linewidth=1.8)
                _plot_density(ax, dists[label], f"{label} (n = {dists[label].n:,})", st.pop("color"), xlim=xlim,
                              log=True, **st)
            ax.set_title(title)
            ax.set_xlabel("Total precipitation per accumulation window (mm)")
            ax.set_ylabel(f"{pdf_label('mm')}, logarithmic axis")
        axes[1].legend(loc="upper right")
        src = info[next(iter(runs))]
        tsrc = "no target: copied single forecast refused" if src.get("target") else f"target from {src.get('truth_source')}"
        fig.suptitle(f"tp distribution, every member, leads {', '.join(f'+{s}' for s in steps)} h "
                     f"(input from {src.get('input_source')}, {tsrc})", fontsize=11)
        return save_figure(fig, out_stem, close=True), info


# ---------------------------------------------------------------- 09 TC distributions

def common_kernel_width(samples) -> float:
    """Silverman's width (1.06 x standard deviation x n^-1/5) of the smallest sample: one width for a whole panel."""
    usable = [np.asarray(v, float) for v in samples if np.size(v) >= 2 and np.std(v) > 0]
    if not usable:
        return 1.0
    v = min(usable, key=np.size)
    return float(1.06 * np.std(v) * v.size ** -0.2)


def kernel_density(values, grid, width: float) -> np.ndarray:
    """Gaussian kernel density of ``values`` on ``grid`` (integrates to one)."""
    v = np.asarray(values, float)[:, None]
    z = (np.asarray(grid, float)[None, :] - v) / width
    return np.exp(-0.5 * z * z).sum(axis=0) / (v.shape[0] * width * np.sqrt(2 * np.pi))


def exceedance(values, *, low_tail: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Sorted values and the share of the sample at or beyond each one: >= x (high tail) or <= x (low tail)."""
    v = np.sort(np.asarray(values, float)[np.isfinite(values)])
    n = v.size
    if low_tail:
        return v, np.arange(1, n + 1) / max(n, 1)
    return v, (n - np.arange(n)) / max(n, 1)


def tc_distribution_page(tc_reads: dict[str, Path], cache_dir: Path | None, out_stem: Path,
                         *, wind_col: str = "maxwind300_ms",
                         references: dict[str, Path] | None = None) -> tuple[list[Path], dict]:
    """Central pressure and maximum wind of every member at every storm case (storm_ok cases of the first run),
    model(s), input and target members, and IBTrACS at the same cases.

    ``references``: tc_structure reads of deterministic reference forecasts (label -> folder), e.g. the 4.4 km
    IFS forecast. Their ``model`` rows at the storm cases of the first read are drawn in the target role (black),
    counted as forecasts, not members. A reference that covers fewer leads (iekm stops at +120 h) enters only at
    the cases it has; ``info["references"]`` gives its cases and leads."""
    import matplotlib.pyplot as plt
    import pandas as pd

    from eval.plotting import eval_style, role_style, save_figure

    cases = {lab: pd.read_csv(Path(d) / "cases.csv", dtype={"date": str}) for lab, d in tc_reads.items()}
    first = next(iter(cases))
    c0 = cases[first]
    keys = c0[c0.storm_ok == 1][["event", "date", "lead"]].drop_duplicates()
    kset = set(map(tuple, keys.astype({"lead": int}).itertuples(index=False)))

    def members(df, field):
        d = df[(df.field == field) & (df.found == 1)]
        d = d[[k in kset for k in zip(d.event, d.date, d.lead.astype(int))]]
        return d

    series = [(lab, members(df, "model"), model_style(i)) for i, (lab, df) in enumerate(cases.items())]
    series += [("Input", members(c0, "input"), role_style("input"))]
    truth = members(c0, "truth")
    truth_copied = tc_truth_is_copied(truth)
    if not truth_copied:
        series += [(TARGET, truth, role_style("truth"))]
    ref_info = {}
    for lab, d in (references or {}).items():
        rdf = pd.read_csv(Path(d) / "cases.csv", dtype={"date": str})
        r = members(rdf, "model")
        series += [(lab, r, {**role_style("truth"), "unit": "forecasts"})]
        ref_info[lab] = {"forecasts_found": int(len(r)),
                         "cases_in_read": int(len({k for k in zip(rdf.event, rdf.date, rdf.lead.astype(int))} & kset)),
                         "leads": sorted({int(x) for x in r.lead})}
    bt_p, bt_w = [], []
    if cache_dir:
        from datetime import datetime, timedelta

        from eval.evaluators.tc_obs.core.reference import best_track_at, load_cache

        bt, _, _ = load_cache(cache_dir)
        for e, d, l in sorted(kset):
            b = best_track_at(bt, e, datetime.strptime(d, "%Y%m%d") + timedelta(hours=int(l)))
            if b is not None:
                bt_p.append(b.get("pmin_hpa", np.nan))
                bt_w.append(b.get("wind_ms", np.nan))
    info = {"cases": len(kset), "dates": len({k[1] for k in kset}), "events": sorted({k[0] for k in kset}),
            "ibtracs_fixes": len(bt_p)}
    if truth_copied:
        info["target"] = COPIED_TARGET_NOTE
    if ref_info:
        info["references"] = ref_info
    # Exceedance curves (owner 26 Nov 2026: no Gaussian kernel, no negative winds): share of members (or of
    # IBTrACS fixes) with wind >= w, and with central pressure <= p, on a log axis that shows the tail.
    with eval_style():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        for ax, col, bt_vals, xlabel, deep_is_low in ((axes[0], "pmin_hpa", bt_p, "Central pressure p (hPa)", True),
                                                      (axes[1], wind_col, bt_w, "Maximum 10 m wind w (m/s)", False)):
            samples = []
            for name, df, st in series:
                if col in df and df[col].notna().any():
                    v = df[col].to_numpy(float)
                    samples.append((name, v[np.isfinite(v)], st))
            b = np.asarray(bt_vals, float)
            b = b[np.isfinite(b)]
            if not samples and not b.size:
                continue
            for name, v, st in samples:
                x, y = exceedance(v, low_tail=deep_is_low)
                ax.step(x, y, where="post" if deep_is_low else "pre", label=f"{name} ({v.size} {st.get('unit', 'members')})", color=st["color"],
                        linestyle=st.get("linestyle", "-"), linewidth=st.get("linewidth", 2))
            if b.size:
                x, y = exceedance(b, low_tail=deep_is_low)
                ax.step(x, y, where="post" if deep_is_low else "pre", color="#7f3b08", linewidth=2.2, label=f"IBTrACS ({b.size} fixes)")
            ax.set_yscale("log")
            ax.set_ylim(min(0.5 / max([v.size for _, v, _ in samples] + [b.size, 1]), 1e-2), 1.05)
            if deep_is_low:
                ax.set_xlim(right=1015)
                ax.set_ylabel("Share with central pressure <= p")
            else:
                ax.set_xlim(left=0)
                ax.set_ylabel("Share with maximum wind >= w")
            ax.set_xlabel(xlabel)
            ax.grid(True, which="both", alpha=0.3)
        axes[1].legend(loc="upper right", fontsize=8.5)
        fig.suptitle(f"Tropical cyclones: {info['cases']} cases, {len(info['events'])} storms, "
                     f"{info['dates']} start dates, members that hold the storm", fontsize=11)
        return save_figure(fig, out_stem, close=True), info
