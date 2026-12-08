"""Configurations of ``eval.cli obs score``: the obs_points settings without a lane.

Before 8 Dec 2026 every station read outside a lane's own cluster and settings was a hand-written wrapper that
called ``runner.run`` with a literal dict or monkeypatched ``runner.resolve_config`` (13 kits in the docs repo,
the quaver-conform dict copied 8 times: S24 hand-made card, conformity T1/T2, the four-lane spread baselines, the
GS-RoPE score rows). ``obs score`` builds the same dict from a preset, ``--set`` keys and ``--add-region``
boxes, and calls the same runner, so the outputs are those of ``evaluate --only obs_points``.

Presets
  lane    Nothing set: the evaluator's own defaults (regions all, e2box, europe, 40-70N, 25-40N, 10-25N; radii
          0/18/36 km; height classes; SEEPS when the cache allows it; box-edge strip 1 degree on regional grids).
  quaver  The settings of conformity tests T1/T2 (26 Nov-1 Dec 2026) and the S24 hand-made card: station-density
          weights over every observation of the valid time, nearest point only (radius 0), no SEEPS, no height
          classes, no box-edge strip, lapse 0.0065 K/m, at least 30 stations, regions = all + quaver's card domains
          (vtbconf domains.yaml, bounds included): n.hem 20..90N, s.hem 90..20S, tropics 20S..20N, e2box, europe.
"""
from __future__ import annotations

import copy
from typing import Any, Iterable

QUAVER_DOMAINS = {
    "n.hem": [20.0, 90.0, -180.0, 180.0],
    "s.hem": [-90.0, -20.0, -180.0, 180.0],
    "tropics": [-20.0, 20.0, -180.0, 180.0],
    "e2box": [11.0, 69.0, -79.0, 39.0],
    "europe": [35.0, 75.0, -12.5, 42.5],
}

PRESETS: dict[str, dict[str, Any]] = {
    "lane": {},
    "quaver": {
        "regions": {"all": None, **QUAVER_DOMAINS},
        "weighting": "station_density",
        "density_population": "all",
        "station_set": "per_row",
        "radii": [0.0],
        "seeps": False,
        "height_classes": {},
        "box_edge_deg": 0.0,
        "lapse_rate": 0.0065,
        "min_stations": 30,
        "max_km": 15.0,
    },
}


def parse_region(text: str) -> tuple[str, list[float] | None]:
    """``name=lat0,lat1,lon0,lon1`` (degrees, lon -180..180, bounds included) or ``name=all``."""
    name, sep, box = text.partition("=")
    name = name.strip()
    if not (sep and name):
        raise ValueError(f"--add-region {text!r}: expected NAME=lat0,lat1,lon0,lon1 or NAME=all")
    if box.strip().lower() in ("all", "none", "null"):
        return name, None
    vals = [float(v) for v in box.split(",")]
    if len(vals) != 4 or vals[0] > vals[1] or vals[2] > vals[3]:
        raise ValueError(f"--add-region {text!r}: need lat0 <= lat1 and lon0 <= lon1, four numbers")
    return name, vals


# keys the obs_points block reads besides those resolve_config returns
# (the cache comes only from --cache: a --set cache would be overridden by it, so it is refused as unknown)
_EXTRA_KEYS = {"plot_regions", "run_label"}
# keys whose value is a list: a scalar given with --set is wrapped (--set dates=20250701, --set vars=tp)
_LIST_KEYS = {"vars", "dates", "steps", "radii", "thresholds", "wind_thresholds", "plot_regions"}
# keys where an empty --set value means off (height_classes={} , switches False); on every other key it means default
_OFF_KEYS = {"height_classes": {}, "seeps": False, "competitor_ensembles": False, "native_input": False}
# keys read as plain text, not YAML scalars, also inside [..]: --set steps=024 or [024] is step 24 (not octal 20),
# run_label=2026-12-08 stays text (not a date), weighting=off is refused (not YAML False, which fell back to a default)
_TEXT_KEYS = {"dates", "steps", "run_label", "weighting", "station_set", "density_population", "tp_obs_var",
              "model_height_column", "input_height_column"}


def known_keys() -> set[str]:
    from eval.evaluators.obs_points.runner import resolve_config

    return set(resolve_config({})) | _EXTRA_KEYS


def build_config(preset: str = "lane", sets: Iterable[tuple[str, Any]] = (), add_regions: Iterable[str] = (),
                 dates: Iterable[str] | None = None, steps: Iterable[int] | None = None) -> dict:
    """The obs_points block for ``runner.run``: the preset, then ``--set`` keys (whole values: a mapping or list
    replaces the preset's; unknown keys are refused, a scalar or a comma string for a list key becomes a list, an empty value restores the default, except on height_classes, seeps, competitor_ensembles and native_input, which it turns off), then the ``--add-region`` boxes added to the regions in force (the evaluator's
    default regions when neither the preset nor --set gives any), then dates and steps."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    cfg = copy.deepcopy(PRESETS[preset])
    known = known_keys()
    for key, value in sets:
        key = str(key)
        if key not in known:
            raise ValueError(f"--set {key}: not an obs_points key; known keys: {sorted(known)}")
        if value is None:
            if key in _OFF_KEYS:                  # --set height_classes= / seeps= : off
                cfg[key] = copy.deepcopy(_OFF_KEYS[key])
            else:                                 # --set vars= / tp_obs_var= : back to the evaluator's default
                cfg.pop(key, None)
            continue
        if key in _LIST_KEYS and isinstance(value, str):
            value = [v.strip() for v in value.split(",") if v.strip()]     # --set steps=24,48 or vars=tp
            if not value:     # --set dates=, : refused (an empty list would mean every date)
                raise ValueError(f"--set {key}: the text names no value; use {key}= alone for the default")
        elif key in _LIST_KEYS and not isinstance(value, (list, tuple)):
            value = [value]
        cfg[key] = value
    extra = dict(parse_region(r) for r in add_regions)
    if extra:
        from eval.evaluators.obs_points.runner import DEFAULT_REGIONS

        base = cfg.get("regions")
        cfg["regions"] = {**copy.deepcopy(DEFAULT_REGIONS if base is None else base), **extra}
    if dates:
        cfg["dates"] = [str(d) for d in dates]
    if steps:
        cfg["steps"] = [int(s) for s in steps]
    return cfg


def parse_sets(raw: Iterable[str] | None) -> list[tuple[str, Any]]:
    """``--set KEY=VALUE`` items, VALUE read as YAML (``--set radii=[0]``, ``--set seeps=false``)."""
    import yaml

    out = []
    for item in raw or []:
        key, sep, value = item.partition("=")
        if not (sep and key.strip()):
            raise ValueError(f"--set {item!r}: expected KEY=VALUE, e.g. radii=[0] or weighting=none")
        key, text = key.strip(), value.strip()
        if not text:
            out.append((key, None))
        elif key in _TEXT_KEYS:                   # comma-split as text by build_config; [024, 048] too (no octal)
            if key in _LIST_KEYS and text.startswith("[") and text.endswith("]"):   # run_label=[ema] stays text
                text = ",".join(v.strip().strip("'\"") for v in text[1:-1].split(","))
            out.append((key, text))
        else:
            out.append((key, yaml.safe_load(value)))
    return out
