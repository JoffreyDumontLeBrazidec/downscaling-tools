from pathlib import Path

from eval.evaluators.tctracks.core.pipeline import TCTrackerConfig, build_tctracker_command, render_slurm_script, surface_grib_path


def _cfg(tmp_path: Path, **kw) -> TCTrackerConfig:
    return TCTrackerConfig(lane="x", expver="0001", output_dir=tmp_path, dates=("20260901",), members=(3,), **kw)


def test_default_uses_module_tracker(tmp_path):
    cfg = _cfg(tmp_path)
    t = cfg.targets[0]
    assert build_tctracker_command(cfg, t)[0] == "tctracker"
    assert surface_grib_path(cfg, t) == ""


def test_file_input_route(tmp_path):
    cfg = _cfg(tmp_path, tracker_script="/w/tctracker.sh", surface_grib="/g/{date}/m{mem3}_{member}.grib", grid=2560, vorticity=True)
    t = cfg.targets[0]
    cmd = build_tctracker_command(cfg, t)
    assert cmd[0] == "/w/tctracker.sh"
    assert cmd[cmd.index("-r") + 1] == "2560"
    assert cmd[cmd.index("-v") + 1] == "true"
    assert surface_grib_path(cfg, t) == "/g/20260901/m003_3.grib"
    script = render_slurm_script(cfg, "/code", "")
    assert "--surface-grib" in script and "--tracker-script" in script
