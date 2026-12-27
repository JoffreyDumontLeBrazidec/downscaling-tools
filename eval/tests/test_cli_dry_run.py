"""Tests for CLI --dry-run mode."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest


# The checkout this test file belongs to, so the subprocess tests exercise the code under test
# and not whichever copy of the repository happens to live at a fixed path.
CODE_ROOT = str(Path(__file__).resolve().parents[2])


def _cli_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = CODE_ROOT + ":" + env.get("PYTHONPATH", "")
    return env


def _write_truth_bundle(path):
    import xarray as xr

    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(
        {"target_hres_10u": ("point_hres", [1.0])},
        attrs={"has_target_hres_fields": "yes"},
    ).to_netcdf(path)


def test_cli_evaluate_dry_run(tmp_path):
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "evaluate",
            "--dry-run",
            "--lane", "o96_o320",
            "--predictions-dir", str(tmp_path),
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert '"lane": "o96_o320"' in result.stdout


def test_cli_run_dry_run():
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "run",
            "--dry-run",
            "--lane", "o96_o320",
            "--checkpoint", "/tmp/test.ckpt",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert '"lane": "o96_o320"' in result.stdout


def test_cli_evaluate_accepts_quaver_as_a_registered_evaluator(tmp_path):
    """quaver is a registered diagnostic evaluator (eval/evaluators/registry.py), so --only accepts it."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "evaluate",
            "--dry-run",
            "--lane", "o96_o320",
            "--predictions-dir", str(tmp_path),
            "--only", "quaver",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert '"evaluators": [\n    "quaver"\n  ]' in result.stdout


def test_cli_evaluate_rejects_an_unknown_evaluator(tmp_path):
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "evaluate",
            "--dry-run",
            "--lane", "o96_o320",
            "--predictions-dir", str(tmp_path),
            "--only", "not_an_evaluator",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode != 0
    assert "Unknown evaluator(s) in --only: ['not_an_evaluator']" in result.stderr


def test_run_evaluators_raises_when_evaluator_run_fails(tmp_path, monkeypatch):
    """Evaluator run() exceptions must fail the CLI/job instead of producing empty scores."""
    from eval.cli import evaluate as eval_cli

    evaluator_name = "broken_for_test"
    module_name = f"eval.evaluators.{evaluator_name}"
    fake_module = types.ModuleType(module_name)

    def run(*args, **kwargs):
        raise FileNotFoundError("No predictions_*.nc files found in rendered path")

    fake_module.EVALUATOR_SPEC = {}
    fake_module.run = run

    monkeypatch.setitem(sys.modules, module_name, fake_module)
    monkeypatch.setattr(eval_cli, "ALL_EVALUATORS", [evaluator_name])

    with pytest.raises(RuntimeError, match="broken_for_test.run"):
        eval_cli._run_evaluators(
            tmp_path / "predictions",
            {},
            [evaluator_name],
            tmp_path,
        )


def test_run_scoreboard_raises_when_no_scores(tmp_path):
    """A scoreboard with no records is a failed evaluation, not a successful empty result."""
    from eval.cli import scoreboard as eval_cli

    with pytest.raises(RuntimeError, match="Scoreboard produced no scores"):
        eval_cli._run_scoreboard(tmp_path, {}, ["tc"], tmp_path)


def test_cli_predict_num_gpus_per_model_override():
    """--num-gpus-per-model on CLI surfaces in resolved predict config."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "predict",
            "--dry-run",
            "--lane", "o1280_o2560",
            "--checkpoint", "/tmp/test.ckpt",
            "--num-gpus-per-model", "2",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert '"num_gpus_per_model": 2' in result.stdout


def test_cli_predict_weather_states_override():
    """--weather-states on CLI surfaces in resolved predict config as a list."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "predict",
            "--dry-run",
            "--lane", "o96_o320",
            "--checkpoint", "/tmp/test.ckpt",
            "--weather-states", "10u,2t,z_500",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    # The override propagates through _build_lane_overrides -> predict.weather_states.
    assert '"weather_states": [' in result.stdout
    assert '"10u"' in result.stdout
    assert '"2t"' in result.stdout
    assert '"z_500"' in result.stdout


def test_cli_exports_host_env_vars(tmp_path, monkeypatch):
    """Host config environment_setup.exports must be applied to os.environ."""
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("GRID_DIR", raising=False)
    # Invoke a dry-run as a subprocess that prints DATA_DIR after eval.cli main has run.
    # Easier: import main directly and verify os.environ side effect.
    from eval import cli as eval_cli
    eval_cli.main([
        "evaluate",
        "--dry-run",
        "--lane", "o1280_o2560",
        "--host", "atos_ag",
        "--predictions-dir", str(tmp_path),
    ])
    # atos_ag.yaml declares DATA_DIR=/home/mlx/ai-ml/datasets/ in environment_setup.exports
    assert os.environ.get("DATA_DIR") == "/home/mlx/ai-ml/datasets/"
    assert os.environ.get("GRID_DIR") == "/home/mlx/ai-ml/grids/"


def test_cli_exports_dont_overwrite_existing(tmp_path, monkeypatch):
    """A pre-existing env var must not be clobbered by host_config exports."""
    monkeypatch.setenv("DATA_DIR", "/user/override")
    from eval import cli as eval_cli
    eval_cli.main([
        "evaluate",
        "--dry-run",
        "--lane", "o1280_o2560",
        "--host", "atos_ag",
        "--predictions-dir", str(tmp_path),
    ])
    assert os.environ.get("DATA_DIR") == "/user/override"


def test_cli_predict_output_dir_override(tmp_path):
    """--output-dir on predict surfaces in resolved config."""
    out = tmp_path / "my_run"
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "predict",
            "--dry-run",
            "--lane", "o1280_o2560",
            "--checkpoint", "/tmp/test.ckpt",
            "--output-dir", str(out),
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert f'"output_dir": "{out}"' in result.stdout


def test_cli_predict_num_gpus_per_model_lane_default():
    """Lane YAML predict.num_gpus_per_model is surfaced without CLI override."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "predict",
            "--dry-run",
            "--lane", "o1280_o2560",
            "--checkpoint", "/tmp/test.ckpt",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert '"num_gpus_per_model": 4' in result.stdout


def test_cli_prepml_o320_o1280_dry_run_uses_four_gpu_parallel_config():
    """o320_o1280 PrepML preview must preserve the lane's 4-GPU model posture."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "predict",
            "--dry-run",
            "--mode", "prepml",
            "--lane", "o320_o1280",
            "--checkpoint", "/tmp/test.ckpt",
            "--expver", "test",
            *([] if Path("/home/ecm5702").exists() else ["--allow-unfixed-runner"]),   # the runner venv is on Atos only
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert '"num_gpus_per_model": 4' in result.stdout
    assert "base_runner: downscaling" in result.stdout
    assert "world_size: 4" in result.stdout
    assert "gpus_per_node: 4" in result.stdout
    assert "'#SBATCH --gres=gpu:4'" in result.stdout


def test_cli_num_chunks_override_sets_all_inference_chunk_envs():
    """--num-chunks overrides block, processor, and mapper env knobs together."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "predict",
            "--dry-run",
            "--lane", "o320_o1280",
            "--checkpoint", "/tmp/test.ckpt",
            "--num-chunks", "64",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert '"ANEMOI_INFERENCE_NUM_CHUNKS": "64"' in result.stdout
    assert '"ANEMOI_INFERENCE_NUM_CHUNKS_PROCESSOR": "64"' in result.stdout
    assert '"ANEMOI_INFERENCE_NUM_CHUNKS_MAPPER": "64"' in result.stdout


def test_cli_o320_o1280_predict_accepts_ac_host():
    """Since 2026-09-04 the o320_o1280 lane allows predict on AC as well as AG (see the lane file)."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "predict",
            "--dry-run",
            "--lane", "o320_o1280",
            "--host", "atos_ac",
            "--checkpoint", "/tmp/test.ckpt",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert '"host": "atos_ac"' in result.stdout


def test_cli_o320_o1280_predict_rejects_a_host_the_lane_does_not_allow():
    """A host outside the lane's allowed_hosts for the stage is still a hard error."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "predict",
            "--dry-run",
            "--lane", "o320_o1280",
            "--host", "atos_ac_pristine",
            "--checkpoint", "/tmp/test.ckpt",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode != 0
    assert (
        "Lane 'o320_o1280' stage 'predict' must be run on host(s) "
        "['atos_ag', 'atos_ac', 'jupiter']; got 'atos_ac_pristine'"
    ) in result.stderr


def test_cli_o320_o1280_evaluate_defaults_to_ac(tmp_path):
    """o320->o1280 downstream evaluation defaults to AC, not the prediction host."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "evaluate",
            "--dry-run",
            "--lane", "o320_o1280",
            "--predictions-dir", str(tmp_path),
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert '"host": "atos_ac"' in result.stdout


def test_cli_o320_o1280_evaluate_rejects_ag_host(tmp_path):
    """o320->o1280 downstream evaluation is AC-only."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "evaluate",
            "--dry-run",
            "--lane", "o320_o1280",
            "--host", "atos_ag",
            "--predictions-dir", str(tmp_path),
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode != 0
    assert (
        "Lane 'o320_o1280' stage 'evaluate' must be run on host(s) ['atos_ac']; "
        "got 'atos_ag'"
    ) in result.stderr


def test_cli_o320_o1280_run_is_rejected_for_split_hosts():
    """The single-host run pipeline is invalid for split AG-predict/AC-evaluate lanes."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "run",
            "--dry-run",
            "--lane", "o320_o1280",
            "--checkpoint", "/tmp/test.ckpt",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode != 0
    assert (
        "Lane 'o320_o1280' stage 'run' cannot be run as a single-host stage"
    ) in result.stderr


def test_cli_predict_bundle_dir_without_source_grib_root(tmp_path, monkeypatch):
    """--bundle-dir without --source-grib-root is used as input_root (no rebuild)."""
    from unittest.mock import patch
    from eval.cli import predict as eval_cli

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    bundles = tmp_path / "bundles_with_y"
    bundles.mkdir()
    _write_truth_bundle(bundles / "bundle_date20250926_mem01_step024.nc")
    captured = {}

    def fake_run(cmd, check):
        captured["cmd"] = cmd
        return None

    lane_config = {
        "predict": {
            "members": [1],
            "steps": [24],
            "dates": ["20250926"],
            "num_gpus_per_model": 4,
        },
        "prepare": {
            "bundle_filename_tpl": "bundle_date{date}_mem{member:02d}_step{step:03d}.nc",
            "args": {},
        },
    }
    host_config = {"environment_setup": {"exports": {}}}

    args = type("Args", (), {})()
    args.checkpoint = "/tmp/fake.ckpt"
    args.source_grib_root = None
    args.bundle_dir = str(bundles)
    args.mode = "manual"

    with patch.object(eval_cli.subprocess, "run", side_effect=fake_run):
        eval_cli.cmd_predict(args, lane_config, host_config, tmp_path)

    cmd = captured["cmd"]
    assert "--input-root" in cmd
    input_root_idx = cmd.index("--input-root")
    assert cmd[input_root_idx + 1] == str(bundles)
    # num_gpus_per_model from lane config must be forwarded
    assert "--num-gpus-per-model" in cmd
    ng_idx = cmd.index("--num-gpus-per-model")
    assert cmd[ng_idx + 1] == "4"
    # No SLURM_JOB_ID set → no srun wrap
    assert cmd[0] != "srun"


def test_cli_predict_wraps_in_srun_under_slurm(tmp_path, monkeypatch):
    """num_gpus_per_model > 1 within an sbatch allocation wraps predict.main in srun."""
    from unittest.mock import patch
    from eval.cli import predict as eval_cli

    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    bundles = tmp_path / "bundles_with_y"
    bundles.mkdir()
    _write_truth_bundle(bundles / "bundle_date20250926_mem01_step024.nc")
    captured = {}

    def fake_run(cmd, check):
        captured["cmd"] = cmd
        return None

    lane_config = {
        "predict": {
            "members": [1],
            "steps": [24],
            "dates": ["20250926"],
            "num_gpus_per_model": 4,
        },
        "prepare": {
            "bundle_filename_tpl": "bundle_date{date}_mem{member:02d}_step{step:03d}.nc",
            "args": {},
        },
    }
    host_config = {"environment_setup": {"exports": {}}}

    args = type("Args", (), {})()
    args.checkpoint = "/tmp/fake.ckpt"
    args.source_grib_root = None
    args.bundle_dir = str(bundles)
    args.mode = "manual"

    with patch.object(eval_cli.subprocess, "run", side_effect=fake_run):
        eval_cli.cmd_predict(args, lane_config, host_config, tmp_path)

    cmd = captured["cmd"]
    assert cmd[0] == "srun"
    assert "--ntasks" in cmd
    n_idx = cmd.index("--ntasks")
    assert cmd[n_idx + 1] == "4"
    # No --gpus-per-task: each rank must see all GPUs (model loader uses
    # cuda:<local_rank> and would crash with per-task GPU binding).
    assert "--gpus-per-task" not in cmd
    # The inner Python invocation still carries --num-gpus-per-model
    assert "--num-gpus-per-model" in cmd
    ng_idx = cmd.index("--num-gpus-per-model")
    assert cmd[ng_idx + 1] == "4"


def test_cli_predict_source_grib_root_rejects_srun_rank_context(tmp_path, monkeypatch):
    """Serial prepare must fail before build_bundles when eval.cli is launched under srun."""
    from unittest.mock import patch
    from eval.cli import predict as eval_cli

    # A rank other than 0 in a multi-task step. Rank 0 of a single-task step is allowed (the
    # world-size rule of _assert_serial_prepare_context), so the test must not use that.
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_PROCID", "1")
    monkeypatch.setenv("SLURM_NTASKS", "4")

    lane_config = {
        "predict": {"members": [1], "steps": [24], "dates": ["20230826"]},
        "prepare": {"bundle_filename_tpl": "unused", "args": {}},
    }
    host_config = {"environment_setup": {"exports": {}}}

    args = type("Args", (), {})()
    args.checkpoint = "/tmp/fake.ckpt"
    args.source_grib_root = "/tmp/source"
    args.bundle_dir = str(tmp_path / "bundles")
    args.mode = "manual"

    with patch("eval.prepare.builder.build_bundles") as build_bundles:
        with pytest.raises(SystemExit, match="serial bundle preparation"):
            eval_cli.cmd_predict(args, lane_config, host_config, tmp_path)

    build_bundles.assert_not_called()


def test_cli_predict_source_grib_root_allowed_in_plain_sbatch(tmp_path, monkeypatch):
    """An sbatch allocation alone is fine; only an actual rank context is rejected."""
    from unittest.mock import patch
    from eval.cli import predict as eval_cli

    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_NTASKS", "4")
    monkeypatch.delenv("SLURM_PROCID", raising=False)
    monkeypatch.delenv("PMI_RANK", raising=False)
    monkeypatch.delenv("RANK", raising=False)

    captured = {}

    def fake_run(cmd, check):
        captured["cmd"] = cmd
        return None

    lane_config = {
        "predict": {
            "members": [1],
            "steps": [24],
            "dates": ["20230826"],
            "num_gpus_per_model": 4,
        },
        "prepare": {
            "bundle_filename_tpl": "bundle_date{date}_mem{member:02d}_step{step:03d}.nc",
            "args": {},
        },
    }
    host_config = {"environment_setup": {"exports": {}}}

    args = type("Args", (), {})()
    args.checkpoint = "/tmp/fake.ckpt"
    args.source_grib_root = "/tmp/source"
    args.bundle_dir = str(tmp_path / "bundles")
    args.mode = "manual"

    with patch("eval.prepare.builder.build_bundles") as build_bundles:
        with patch("eval.prepare.builder.verify_bundles") as verify_bundles:
            with patch.object(eval_cli.subprocess, "run", side_effect=fake_run):
                eval_cli.cmd_predict(args, lane_config, host_config, tmp_path)

    build_bundles.assert_called_once()
    verify_bundles.assert_called_once()
    assert captured["cmd"][0] == "srun"


def test_cli_predict_bundle_dir_warns_on_truthless_prepare_lane(tmp_path, monkeypatch, capsys):
    """Truthless bundles are allowed with a loud warning (non-blocking project policy, see
    eval.prepare.builder.validate_truth_bundle); the prediction call is still made."""
    from unittest.mock import patch

    import xarray as xr
    from eval.cli import predict as eval_cli

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    bundle_dir = tmp_path / "bundles"
    bundle_dir.mkdir()
    xr.Dataset({"in_lres_10u": ("point_lres", [1.0])}).to_netcdf(
        bundle_dir / "bundle_date20230826_mem01_step024.nc"
    )

    lane_config = {
        "predict": {"members": [1], "steps": [24], "dates": ["20230826"]},
        "prepare": {
            "bundle_filename_tpl": "bundle_date{date}_mem{member:02d}_step{step:03d}.nc",
            "args": {},
        },
    }
    host_config = {"environment_setup": {"exports": {}}}

    args = type("Args", (), {})()
    args.checkpoint = "/tmp/fake.ckpt"
    args.source_grib_root = None
    args.bundle_dir = str(bundle_dir)
    args.mode = "manual"

    captured = {}

    def fake_run(cmd, check):
        captured["cmd"] = cmd

    with patch.object(eval_cli.subprocess, "run", side_effect=fake_run):
        eval_cli.cmd_predict(args, lane_config, host_config, tmp_path)

    assert "no target_hres_* variables" in capsys.readouterr().out
    assert captured["cmd"][captured["cmd"].index("--input-root") + 1] == str(bundle_dir)


def test_cli_predict_tc_o320_o1280_fast_harness_dry_run():
    """tc_o320_o1280 previews as a one-rank local TC harness, not a scoreboard lane."""
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "predict",
            "--dry-run",
            "--lane", "tc_o320_o1280",
            "--checkpoint", "/tmp/test.ckpt",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert '"lane": "tc_o320_o1280"' in result.stdout
    assert '"num_gpus_per_model": 1' in result.stdout
    assert '"cut_graph": true' in result.stdout
    assert '"label": "franklin_idalia_full250_box"' in result.stdout
    assert '"analysis_expid": "target O1280"' in result.stdout
    assert '"grib_dir": null' in result.stdout


def test_cli_tctracker_dry_run():
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "tctracker",
            "--dry-run",
            "--lane", "o96_o320_unified_full",
            "--host", "atos_ac",
            "--expver", "j761",
            "--dates", "20230826",
            "--members", "1",
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert '"subcommand", "tctracker"' not in result.stdout
    assert '"target_count": 1' in result.stdout
    assert '"expver": "j761"' in result.stdout
    assert '"tag": "j761_20230826_00_m001_o320_tracks"' in result.stdout


def test_cli_evaluate_on_a_host_file_warns_instead_of_refusing(tmp_path):
    """A host given as a YAML path (MN5, a Leonardo read kit) is the caller's declaration: an unlisted host file
    warns and runs; the same host by name stays refused (test above). The effective config records the file."""
    import yaml

    host = yaml.safe_load((Path(CODE_ROOT) / "eval" / "config" / "hosts" / "atos_ag.yaml").read_text())
    host_path = tmp_path / "mn5_kit.yaml"
    host_path.write_text(yaml.safe_dump(host))
    result = subprocess.run(
        [
            sys.executable, "-m", "eval.cli", "evaluate",
            "--dry-run",
            "--lane", "o320_o1280",
            "--host", str(host_path),
            "--predictions-dir", str(tmp_path),
        ],
        capture_output=True, text=True, env=_cli_env(), cwd=CODE_ROOT,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert "does not vouch for" in result.stderr
    assert str(host_path) in result.stdout


def test_load_host_reads_a_yaml_path_and_validates_it(tmp_path):
    import yaml

    from eval.config.loader import ConfigValidationError, host_file, load_host

    assert host_file("atos_ac") is None and host_file("./x.yaml") is not None
    good = yaml.safe_load((Path(CODE_ROOT) / "eval" / "config" / "hosts" / "jupiter.yaml").read_text())
    (tmp_path / "ok.yaml").write_text(yaml.safe_dump(good))
    assert load_host(str(tmp_path / "ok.yaml"))["code_root"] == good["code_root"]
    del good["scheduler"]
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(good))
    with pytest.raises(ConfigValidationError):
        load_host(str(tmp_path / "bad.yaml"))
    with pytest.raises(FileNotFoundError):
        load_host(str(tmp_path / "missing.yaml"))


def test_host_file_keeps_the_single_host_and_named_host_gates(tmp_path):
    """Fable review of PR 81: a host file returned before the 'run: []' check, and a path into eval/config/hosts/
    bypassed the gate of that named host."""
    import yaml

    from eval.config.loader import ConfigValidationError, load_lane, validate_lane_host_compatible

    lane = load_lane("o320_o1280")
    host = yaml.safe_load((Path(CODE_ROOT) / "eval" / "config" / "hosts" / "atos_ag.yaml").read_text())
    own = tmp_path / "mn5.yaml"
    own.write_text(yaml.safe_dump(host))
    with pytest.raises(ConfigValidationError, match="single-host"):
        validate_lane_host_compatible("o320_o1280", lane, str(own), stage="run")
    named = str(Path(CODE_ROOT) / "eval" / "config" / "hosts" / "atos_ag.yaml")
    with pytest.raises(ConfigValidationError, match="must be run on host"):
        validate_lane_host_compatible("o320_o1280", lane, named, stage="evaluate")
    validate_lane_host_compatible("o320_o1280", lane, str(own), stage="evaluate")   # warns, runs


def test_rendered_job_passes_a_host_file_on_to_its_eval_cli(tmp_path):
    """Fable review of PR 81: the sbatch took its header from the host file while the inner eval.cli resolved the
    lane's default host."""
    import yaml

    from eval.jobs.renderer import render_sbatch

    host = yaml.safe_load((Path(CODE_ROOT) / "eval" / "config" / "hosts" / "atos_ac.yaml").read_text())
    own = tmp_path / "kit_host.yaml"
    own.write_text(yaml.safe_dump(host))
    script = render_sbatch(lane="o320_o1280_sigma10k", host=str(own), checkpoint="/tmp/test.ckpt", mode="evaluate",
                           overrides={"--predictions-dir": "/tmp/predictions", "--only": "tc"})
    assert f"--host {own.resolve()}" in script
    named = render_sbatch(lane="o320_o1280_sigma10k", host="atos_ac", checkpoint="/tmp/test.ckpt", mode="evaluate",
                          overrides={"--predictions-dir": "/tmp/predictions", "--only": "tc"})
    assert "--host" not in named
