"""``eval.cli evaluate``: run evaluators on existing predictions.

Also holds ``_run_evaluators``, the loop that imports each evaluator package and
calls its ``run``, ``score`` and ``plot`` (the contract is in
``eval/evaluators/base.py``); ``eval.cli run`` reuses it after predicting.
"""
from __future__ import annotations

import argparse
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval import lean_layout
from eval.cli._common import (
    ALL_EVALUATORS, LOG, Command, _update_effective_config_completion, _parse_csv_or_none,
    add_common_args, add_lane_override_args, evaluator_registry,
)
from eval.cli._selection import add_evaluator_filter_args
from eval.shared.edge_strip import configured as edge_strip_configured

SUMMARY = "Run evaluators on existing predictions."


def register(subparsers) -> argparse.ArgumentParser:
    p = subparsers.add_parser("evaluate", help=SUMMARY, description=SUMMARY)
    add_common_args(p)
    p.add_argument(
        "--predictions-dir", required=True,
        help="Directory containing the prediction .nc files.",
    )
    add_evaluator_filter_args(p)
    add_lane_override_args(p)
    p.add_argument(
        "--checkpoint", default=None,
        help="Path to the model checkpoint, for evaluators that need it (for example sigma_loss).",
    )
    p.add_argument(
        "--overwrite", action="store_true", default=False,
        help="Allow re-running over existing evaluator outputs.",
    )
    p.add_argument(
        "--plot-only", action="store_true", default=False,
        help="Skip run() and score(); re-render plot() against the existing results. "
             "Cheap way to re-plot after a plotting fix.",
    )
    p.add_argument(
        "--output-dir", default=None,
        help="Output directory (default: <scratch>/eval/<lane>/run_<TS>). "
             "Use it with --plot-only to target an existing run directory.",
    )
    p.add_argument(
        "--run-label", default="",
        help="Short display label for this run, used in TC and plot legends "
             "(default: derived from the predictions directory name).",
    )
    p.add_argument(
        "--expver", default=None,
        help="PrepML/FDB expver of the run being evaluated. When set, the quaver "
             "probabilistic scorecard runs automatically (FDB-based).",
    )
    p.add_argument(
        "--vs-baseline", action="store_true", default=False,
        help="After evaluating, diff this run's scores against the lane BASELINE "
             "(top of the lane scoreboard) and write scoreboard/vs_baseline.md.",
    )
    return p


def _write_evaluator_status(
    output_dir: Path, name: str, status: str, detail: str = "",
) -> None:
    """C4: record a per-evaluator status (ran/skipped/failed) into the run dir.

    Statuses accumulate in ``<output_dir>/evaluators/status.json`` so an
    operator (or a later automated check) can see exactly which evaluators ran,
    which were skipped, and which failed. Best-effort: never raise.
    """
    try:
        status_path = output_dir / "evaluators" / "status.json"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {}
        if status_path.exists():
            try:
                data = json.loads(status_path.read_text())
            except (json.JSONDecodeError, OSError):
                data = {}
        entry: dict[str, str] = {
            "status": status,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        if detail:
            entry["detail"] = detail
        data[name] = entry
        status_path.write_text(json.dumps(data, indent=2, default=str) + "\n")
    except Exception:
        LOG.warning("Could not write evaluator status for '%s' (non-fatal)", name)


def _host_mismatch(name: str) -> str | None:
    """Why ``name`` cannot run on this machine, or None when it can.

    Some evaluators depend on a tool that exists on one Atos cluster only (the
    registry's ``host_prefix``; for example gptosp for spectra_ecmwf_v2 is on AC
    only). On any other host the evaluator is skipped with a warning rather than
    failing the whole evaluation.
    """
    import socket

    entry = evaluator_registry.get(name)
    prefix = entry.host_prefix if entry else None
    if not prefix:
        return None
    hostname = socket.gethostname()
    if hostname.startswith(prefix):
        return None
    return (
        f"it needs a host whose name starts with '{prefix}' "
        f"(current host: {hostname}); run it on Atos {prefix.upper()} with --only {name}"
    )


def _lane_block(lane_config: dict, name: str) -> dict:
    """The lane's ``<name>:`` block, or the block under a former name of a renamed evaluator.

    Tracked lanes written before a rename keep the old block name (a canonical lane
    edit changes a certified hash), so the old block is read when the lane has none
    under the new name.
    """
    if name in lane_config:
        return lane_config.get(name) or {}
    for old_name in evaluator_registry.former_names(name):
        if old_name in lane_config:
            LOG.warning(
                "Lane block '%s:' is deprecated; read it for '%s'. Rename the block to '%s:'.",
                old_name, name, name,
            )
            return lane_config.get(old_name) or {}
    return {}


def _declared_evaluators(
    lane_config: dict, evaluators: list[str], *, checkpoint: str | None,
) -> list[str]:
    """C4: the set of evaluators the lane DECLARES and that *should* produce output.

    Starts from the requested set (already resolved from the lane's
    ``evaluator_groups.default`` upstream) and drops evaluators that are
    legitimately not expected to run in this invocation:
      - unknown evaluators (not in ALL_EVALUATORS),
      - evaluators whose ``requires`` cannot be satisfied (e.g. need a
        checkpoint when none was passed).
    Anything left is expected to produce output; a declared-but-missing
    evaluator is therefore a real gap, not an intentional skip.
    """
    declared: list[str] = []
    for name in evaluators:
        if name not in ALL_EVALUATORS:
            continue
        if _host_mismatch(name):
            # Cannot run on this machine; skipped with a warning, not a gap.
            continue
        try:
            mod = importlib.import_module(f"eval.evaluators.{name}")
        except ImportError:
            # Import failure is itself a failure (collected separately); count it
            # as declared so the run still fails on it.
            declared.append(name)
            continue
        requires = getattr(mod, "EVALUATOR_SPEC", {}).get("requires", [])
        if "checkpoint" in requires and not checkpoint:
            # Cannot run without a checkpoint — not an unexpected gap.
            continue
        declared.append(name)
    return declared


# Evaluators that leave the box-edge strip out of every number on a regional grid (or read no field), so the
# slot-head edge artefact (docs ablation note s21) cannot reach their output. Each applies
# eval.shared.edge_strip (box_edge_mask, width box_edge_deg, default 1 degree); an evaluator whose block sets
# box_edge_deg: 0 is no longer safe and is gated like the others. Not in the set:
#   sigma_loss   its loss is the model's training loss over every target point of the validation batch; it
#                has no point coordinates to drop the strip with, so it is gated (EVAL_ALLOW_EDGE_ARTEFACT=1).
#   spectra_ecmwf_v2, spectra_coherence   global spherical-harmonic spectra; a regional box is not a
#                valid input (spectra_coherence refuses unfilled HEALPix maps), so there is no strip to drop.
#   displacement  refuses regional files (its driver is up @ x on the global grid).
#   quaver       scores FDB fields with the external quaver tool, which cannot leave the strip out.
EDGE_STRIP_SAFE = frozenset({
    "probabilistic", "box_spectra", "obs_points", "obs_imerg", "describe", "mlflow",
    "surface", "precip_scores", "tc", "texture", "wind_extremes", "spread_proxy", "precip_dist",
    "precip_events", "local_global", "lane_diagnostics", "shape", "precip_read",
    "tc_structure", "tc_obs", "zoom_maps", "region_plot", "tp_maps", "storm_maps",
})
_EDGE_SCAN_CACHE: dict[str, dict] = {}


def _edge_artefact_gate(predictions_dir: Path, output_dir: Path) -> dict:
    """Scan the predictions once for the slot-head box-edge artefact; write ``edge_artefact.json`` in the run dir.

    Set EVAL_ALLOW_EDGE_ARTEFACT=1 to run every evaluator anyway (the outputs are then contaminated at the edge)."""
    import os

    from eval.shared.edge_strip import scan_edge_artefact

    key = str(Path(predictions_dir).resolve())
    if key not in _EDGE_SCAN_CACHE:
        try:
            _EDGE_SCAN_CACHE[key] = scan_edge_artefact(Path(predictions_dir))
        except Exception as exc:  # noqa: BLE001 - a scan failure must not block the eval
            LOG.warning("edge-artefact scan failed (non-fatal): %s", exc)
            _EDGE_SCAN_CACHE[key] = {"checked": 0, "artefact": False, "detail": f"scan failed: {exc}"}
    res = dict(_EDGE_SCAN_CACHE[key])
    res["allowed_by_env"] = os.environ.get("EVAL_ALLOW_EDGE_ARTEFACT", "") == "1"
    if res.get("artefact"):
        LOG.warning(
            "BOX-EDGE ARTEFACT in %s: %s. Only the strip-safe evaluators %s run%s (docs ablation note s21).",
            predictions_dir, res.get("detail"), sorted(EDGE_STRIP_SAFE),
            "; EVAL_ALLOW_EDGE_ARTEFACT=1 is set, so every evaluator runs and edge numbers are CONTAMINATED"
            if res["allowed_by_env"] else "",
        )
        try:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            (Path(output_dir) / "edge_artefact.json").write_text(json.dumps(res, indent=2) + "\n")
        except OSError:
            LOG.warning("could not write edge_artefact.json", exc_info=True)
    return res


def _run_evaluators(
    predictions_dir: Path,
    lane_config: dict,
    evaluators: list[str],
    output_dir: Path,
    *,
    overwrite: bool = False,
    plot_only: bool = False,
    checkpoint: str | None = None,
    run_label: str = "",
    stages: list[str] | None = None,
) -> list[str]:
    """Run selected evaluators on existing predictions. Returns list of evaluators that ran."""
    evaluators_run: list[str] = []
    failures: list[str] = []
    skip_detail: dict[str, str] = {}   # why an evaluator was skipped, kept for the declared-but-missing line below
    edge = {"artefact": False} if plot_only else _edge_artefact_gate(predictions_dir, output_dir)

    from eval.shared import timing

    for name in evaluators:
        timing.lap(f"evaluator: {name}")
        if evaluator_registry.is_retired(name):
            LOG.warning("Skipping retired evaluator. %s", evaluator_registry.retired_message(name))
            continue
        if name not in ALL_EVALUATORS:
            LOG.warning(
                "Skipping unknown evaluator '%s'. Valid: %s", name, ALL_EVALUATORS
            )
            continue

        _edge_knob = _lane_block(lane_config, name).get("box_edge_deg")
        strip_off = _edge_knob is not None and float(_edge_knob) <= 0.0   # per-evaluator opt-out: gated again
        if edge.get("artefact") and not edge.get("allowed_by_env") and (name not in EDGE_STRIP_SAFE or strip_off):
            detail = (f"box-edge artefact in the predictions ({edge.get('detail')}); '{name}' does not leave the "
                      "edge strip out. Set EVAL_ALLOW_EDGE_ARTEFACT=1 to run it anyway (docs ablation note s21).")
            LOG.warning("Skipping evaluator '%s': %s", name, detail)
            _write_evaluator_status(output_dir, name, "skipped", detail=detail)
            skip_detail[name] = detail
            continue

        mismatch = _host_mismatch(name)
        if mismatch:
            LOG.warning("Skipping evaluator '%s': %s", name, mismatch)
            _write_evaluator_status(output_dir, name, "skipped", detail=mismatch)
            skip_detail[name] = mismatch
            continue

        # Import evaluator module
        try:
            mod = importlib.import_module(f"eval.evaluators.{name}")
        except ImportError as exc:
            LOG.error(
                "Cannot import evaluator 'eval.evaluators.%s'. "
                "Check that the module exists and has no import errors.",
                name,
            )
            failures.append(f"{name}.import: {exc}")
            _write_evaluator_status(output_dir, name, "failed", detail=str(exc))
            continue

        spec = getattr(mod, "EVALUATOR_SPEC", {})

        # Check requirements
        requires = spec.get("requires", [])
        if "checkpoint" in requires and not checkpoint:
            LOG.warning(
                "Skipping evaluator '%s': requires 'checkpoint' but none provided. "
                "Pass --checkpoint to include it.",
                name,
            )
            _write_evaluator_status(
                output_dir, name, "skipped", detail="requires checkpoint (none provided)"
            )
            continue

        # Determine results directory
        results_dir = output_dir / "evaluators" / name
        eval_config = dict(_lane_block(lane_config, name))
        if stages is not None:
            eval_config["stages"] = list(stages)

        # C3: completion is tracked by a `.complete` marker written only after a
        # fully successful run/score/plot. A bare results_dir is NOT proof of
        # completion — a crash or a racing parallel evaluator can leave an empty
        # dir, which previously caused a silent skip.
        complete_marker = results_dir / ".complete"

        if plot_only:
            if not results_dir.exists():
                LOG.warning(
                    "Evaluator '%s' --plot-only: results_dir does not exist (%s). Skipping.",
                    name, results_dir,
                )
                continue
            LOG.info("Re-plotting evaluator (plot-only): %s", name)
        else:
            # C3: skip only when the completion marker exists (and not overwriting).
            if complete_marker.exists() and not overwrite:
                LOG.warning(
                    "Evaluator '%s' already completed at %s (.complete marker present). "
                    "Use --overwrite to re-run. Skipping.",
                    name, results_dir,
                )
                # Already-complete evaluators still count as produced output, so
                # the C4 declared-vs-run diff below does not flag them as missing.
                evaluators_run.append(name)
                _write_evaluator_status(output_dir, name, "skipped")
                continue

            # C3: a dir without the marker is stale (crash/race) — wipe and re-run.
            # --overwrite forces the same path so a fresh run always starts clean.
            if results_dir.exists():
                import shutil
                if not complete_marker.exists():
                    LOG.warning(
                        "Evaluator '%s' results_dir exists without .complete marker "
                        "(stale/partial). Removing and re-running: %s",
                        name, results_dir,
                    )
                shutil.rmtree(results_dir)
            results_dir.mkdir(parents=True, exist_ok=True)

            LOG.info("Running evaluator: %s", name)

        # Run (skipped in plot-only mode)
        run_fn = getattr(mod, "run", None)
        if run_fn is not None and not plot_only:
            try:
                with edge_strip_configured(eval_config):  # box_edge_deg of this evaluator (docs ablation note s21)
                    run_fn(
                        predictions_dir, lane_config, eval_config,
                        output_dir=results_dir, overwrite=overwrite,
                        checkpoint=checkpoint,
                        run_label=run_label,
                    )
            except Exception as exc:
                LOG.error("Evaluator '%s' run() failed", name, exc_info=True)
                failures.append(f"{name}.run: {exc}")
                _write_evaluator_status(output_dir, name, "failed", detail=str(exc))
                continue

        # Score
        score_fn = getattr(mod, "score", None)
        if score_fn is not None:
            try:
                with edge_strip_configured(eval_config):  # box_edge_deg of this evaluator (docs ablation note s21)
                    scores = score_fn(
                        results_dir, lane_config, eval_config,
                        predictions_dir=predictions_dir,
                    )
                if scores:
                    metrics_path = results_dir / "metrics.json"
                    metrics_path.write_text(
                        json.dumps(scores, indent=2, default=str) + "\n"
                    )
            except Exception as exc:
                LOG.error("Evaluator '%s' score() failed", name, exc_info=True)
                failures.append(f"{name}.score: {exc}")
                _write_evaluator_status(output_dir, name, "failed", detail=str(exc))
                continue

        # Plot
        plot_fn = getattr(mod, "plot", None)
        if plot_fn is not None:
            try:
                with edge_strip_configured(eval_config):  # box_edge_deg of this evaluator (docs ablation note s21)
                    plot_fn(results_dir, lane_config, eval_config, output_dir=results_dir)
            except Exception as exc:
                LOG.error("Evaluator '%s' plot() failed", name, exc_info=True)
                failures.append(f"{name}.plot: {exc}")
                _write_evaluator_status(output_dir, name, "failed", detail=str(exc))
                continue

        # C3: write the completion marker only now, after run/score/plot all
        # succeeded, so a future invocation can trust it for skip decisions.
        if not plot_only:
            try:
                complete_marker.write_text(
                    datetime.now(timezone.utc).isoformat() + "\n"
                )
            except OSError:
                LOG.warning("Could not write .complete marker for '%s'", name)
        evaluators_run.append(name)
        _write_evaluator_status(output_dir, name, "ran")
        LOG.info("Evaluator '%s' completed. Output: %s", name, results_dir)
    timing.lap(None)

    # C4: an evaluator that the lane DECLARES but that produced no output (was
    # skipped for a missing requirement, an empty default group entry, etc.)
    # leaves a silent gap. Diff the declared set against what actually ran and
    # treat any declared-but-missing evaluator as a failure so the run cannot
    # "complete" with a hole in it.
    declared = _declared_evaluators(lane_config, evaluators, checkpoint=checkpoint)
    missing = [e for e in declared if e not in evaluators_run]
    for e in missing:
        LOG.error(
            "Declared evaluator '%s' produced no output (skipped or never ran).", e
        )
        why = skip_detail.get(e, "")
        _write_evaluator_status(output_dir, e, "skipped", detail=why)
        failures.append(f"{e}: declared but produced no output" + (f" ({why})" if why else ""))

    if failures:
        failure_lines = "\n".join(f"- {failure}" for failure in failures)
        raise RuntimeError(f"Evaluator failure(s):\n{failure_lines}")

    return evaluators_run


def _resolve_run_root(output_dir: Path) -> Path:
    """Resolve the run root from output_dir. See ``eval.lean_layout``."""
    return lean_layout.resolve_run_root(output_dir)


def _consolidate_plots(output_dir: Path) -> None:
    """Project the evaluator tree into the lean run-root bundle.

    Delegates to ``eval.lean_layout.project_lean_layout``, which lays down the
    top-level deliverables, ``plots/<name>/``, ``data/`` and an assembled
    ``metrics.json`` as a non-destructive, idempotent symlink view over
    ``evaluators/<name>/`` — replacing both the old flat plot copy here and the
    standalone ``finalize_lean_eval_layout.sbatch`` reorg step.

    Best-effort: the projection never raises, so a hiccup can't fail a run whose
    metrics and completion marker are already written.
    """
    lean_layout.project_lean_layout(output_dir)


PROVENANCE_FILES = {
    "obs_points": "run_meta.json", "obs_imerg": "run_meta.json", "probabilistic": "probabilistic_summary.json",
}


def write_run_provenance(output_dir: Path) -> Path | None:
    """``<output_dir>/evaluators/provenance.md``: the provenance block of every evaluator that wrote one
    (verifying field, ensemble construction, area weights, spread form, domain bounds, date spacing and the
    warnings that go with the numbers). Audit of 5 Nov 2026, rule 34(e): quote a score from here, not from
    memory. Best-effort: never raises."""
    try:
        from eval.shared.provenance import provenance_lines

        root = output_dir / "evaluators"
        blocks = []
        for name, fname in PROVENANCE_FILES.items():
            f = root / name / fname
            if not f.exists():
                continue
            try:
                block = json.loads(f.read_text()).get("provenance")
            except (json.JSONDecodeError, OSError):
                continue
            if block:
                blocks.append((name, block))
        if not blocks:
            return None
        lines = ["# Provenance of the scores of this run", "",
                 "Before any number from this run is quoted, its table has to name the verifying field, the "
                 "ensemble construction, the area-weight form, the spread form, the domain bounds and the date "
                 "spacing (docs `epics/misc/20261105_score_and_eval_computation_audit.md`; standing rule 34(e)). "
                 "Headline scores are the ones against observations; gridded scores against the forecast target "
                 "are diagnostics.", ""]
        headline = [n for n, b in blocks if b.get("against_observations")]
        diagnostic = [n for n, b in blocks if not b.get("against_observations")]
        lines.append(f"Headline (against observations): {', '.join(headline) or 'none in this run'}. "
                     f"Diagnostic (vs forecast target): {', '.join(diagnostic) or 'none'}.")
        if not headline:
            lines.append("WARNING: this run has no score against observations; nothing here is a headline score "
                         "(rule 34). Run `obs_points` (and `obs_imerg`, `tc_obs`) before presenting it.")
        for name, block in blocks:
            lines += ["", f"## {name}", ""] + provenance_lines(block)
        out = root / "provenance.md"
        out.write_text("\n".join(lines) + "\n")
        for name, block in blocks:
            for w in block.get("warnings", []):
                LOG.warning("provenance %s: %s", name, w)
        LOG.info("Wrote %s", out)
        return out
    except Exception:
        LOG.warning("Could not write the run provenance (non-fatal)", exc_info=True)
        return None


def run(args: argparse.Namespace, session) -> None:
    predictions_dir = Path(args.predictions_dir)
    evaluators_run = _run_evaluators(
        predictions_dir, session.lane_config, session.evaluators, session.output_dir,
        overwrite=getattr(args, "overwrite", False),
        plot_only=getattr(args, "plot_only", False),
        checkpoint=getattr(args, "checkpoint", None),
        run_label=getattr(args, "run_label", ""),
        stages=_parse_csv_or_none(getattr(args, "stages", None)),
    )
    # C2: record completion FIRST (always), then consolidate plots (non-fatal).
    _update_effective_config_completion(session.output_dir, evaluators_run)
    _consolidate_plots(session.output_dir)
    write_run_provenance(session.output_dir)


COMMANDS = (Command("evaluate", "pipeline", SUMMARY, register, run, needs_lane=True),)
