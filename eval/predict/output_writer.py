"""Prediction dataset serialization and validation."""

from __future__ import annotations

import json
from pathlib import Path

import xarray as xr

from manual_inference.prediction.sampler_spec import describe_sampler

from .dataset_builder import build_prediction_dataset, validate_predictions_dataset
from .distributed_io import Rank0FileWriter
from .seeding import SEED_FORMULA
from .types import EnsemblePrediction, PredictionConfig, PredictionMetadata


def prediction_output_path(output_dir: Path, date: str, step: int) -> Path:
    """Return the canonical predictions filename for a date/step pair."""

    return output_dir / f"predictions_{date}_step{int(step):03d}.nc"


def _sampler_summary(extra_args_json: str) -> str:
    try:
        cfg = json.loads(extra_args_json) if extra_args_json else {}
    except ValueError:
        return ""
    return describe_sampler(cfg) if isinstance(cfg, dict) and cfg else ""


def _weights_path(config: PredictionConfig) -> str:
    # the file load_objects reads (manual_inference/prediction/predict.py inference_weights_name)
    name = config.checkpoint_path.name
    weights = f"inference-{config.ema}-{name}" if config.ema else f"inference-{name}"
    return str(config.checkpoint_path.with_name(weights))


def _metadata_from_ensemble(
    ensemble: EnsemblePrediction,
    config: PredictionConfig,
) -> PredictionMetadata:
    checkpoint_id = config.checkpoint_id or config.checkpoint_path.parent.name or config.checkpoint_path.stem
    if config.ema:
        # EMA weights are another model than the raw weights of the same step
        checkpoint_id = f"{checkpoint_id}:{config.ema}"
    output_weather_states = [str(name) for name in ensemble.weather_states]
    return PredictionMetadata(
        init_date=ensemble.init_date,
        lead_step_hours=ensemble.lead_step_hours,
        member_ids=list(ensemble.member_ids),
        checkpoint_id=checkpoint_id,
        checkpoint_path=str(config.checkpoint_path),
        source_bundle_paths=list(ensemble.source_bundle_paths),
        sampling_config_json=config.extra_args_json,
        sampler_summary=_sampler_summary(config.extra_args_json),
        checkpoint_weights=config.ema or "raw",
        weights_path=_weights_path(config),
        input_provenance=ensemble.input_provenance,
        validation_frequency=config.validation_frequency,
        output_weather_state_mode=config.output_weather_state_mode,
        output_weather_states=output_weather_states,
        target_members_with_data=ensemble.target_members_with_data,
        target_members_missing_data=len(ensemble.members_missing_target),
        target_missing_member_ids=list(ensemble.members_missing_target),
        x_interp_exported=ensemble.x_interp_stack is not None,
        slim_output=bool(config.slim_output),
        missing_target_policy=(
            "all_nan_due_to_allow_missing_target_unsafe" if ensemble.used_missing_target_unsafe else None
        ),
        local_scope_json=config.local_scope_json,
        local_scope_hres_node_count=(
            int(len(ensemble.lon_hres)) if config.local_scope_json and ensemble.lon_hres is not None else 0
        ),
    )


def write_predictions_file(
    ensemble: EnsemblePrediction,
    out_path: Path,
    config: PredictionConfig,
    writer: Rank0FileWriter,
) -> Path:
    """Build, validate, and write the predictions NetCDF file."""

    if writer.global_rank != 0:
        writer.write_or_wait(None, out_path)
        return out_path

    writer._clear_markers(out_path)
    dataset: xr.Dataset | None = None
    try:
        if out_path.exists():
            if config.allow_overwrite:
                out_path.unlink()
            else:
                raise SystemExit(
                    f"Refusing to overwrite existing prediction file: {out_path}. "
                    "Use a fresh output directory or pass --allow-overwrite-existing-files explicitly."
                )

        metadata = _metadata_from_ensemble(ensemble, config)
        dataset = build_prediction_dataset(
            x=ensemble.x_stack,
            y=ensemble.y_stack,
            y_pred=ensemble.y_pred_stack,
            x_interp=ensemble.x_interp_stack,
            lon_lres=ensemble.lon_lres,
            lat_lres=ensemble.lat_lres,
            lon_hres=ensemble.lon_hres,
            lat_hres=ensemble.lat_hres,
            weather_states=ensemble.weather_states,
            init_date=ensemble.init_date,
            lead_step_hours=ensemble.lead_step_hours,
            member_ids=ensemble.member_ids,
            include_member_views=not config.slim_output,
            metadata=metadata,
            # zarr_split route: no bundle; the input_* attributes say where the inputs came from
            source_bundle_paths=ensemble.source_bundle_paths if ensemble.input_provenance is None else None,
        )
        if ensemble.draw_seeds is not None:
            # Rule 31: the file says which noise each member was drawn from.
            dataset.attrs["seeds"] = ",".join(str(int(seed)) for seed in ensemble.draw_seeds)
            dataset.attrs["seed_rule"] = "per_draw"
            dataset.attrs["seed_base"] = int(ensemble.seed_base if ensemble.seed_base is not None else -1)
            dataset.attrs["seed_formula"] = SEED_FORMULA
            # Files of 2 Nov 2026 to 1 Jan 2027 lack these two: with several GPUs per model their noise repeats on
            # every part of the grid (manual_inference/prediction/sharded_noise.py), same seeds or not.
            dataset.attrs["noise_field"] = "full_grid"
            dataset.attrs["gpus_per_model"] = int(config.num_gpus_per_model)
        errors = validate_predictions_dataset(dataset)
        if errors:
            raise ValueError("Invalid predictions dataset before write: " + "; ".join(errors))

        # netCDF/HDF5 cannot serialize bfloat16 (arrives via a .bfloat16() model on some
        # arrays, e.g. truth y). Coerce any bf16 var/coord to float32 before writing. y_pred
        # is already genuine fp32 (its .numpy().astype(float32) upstream would have raised).
        for _n, _v in list(dataset.data_vars.items()):
            if "bfloat" in str(_v.dtype):
                dataset[_n] = _v.astype("float32")
        for _n, _c in list(dataset.coords.items()):
            if "bfloat" in str(_c.dtype):
                dataset = dataset.assign_coords({_n: _c.astype("float32")})
        writer.write_or_wait(dataset, out_path)
    except BaseException as exc:
        writer._mark_failed(out_path, exc)
        raise
    finally:
        if dataset is not None:
            dataset.close()

    with xr.open_dataset(out_path) as written:
        errors = validate_predictions_dataset(written)
        if errors:
            raise ValueError("Invalid predictions dataset after write: " + "; ".join(errors))
    return out_path
