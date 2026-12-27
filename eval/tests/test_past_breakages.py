"""Breakages that no rule over the source can see: one short test each, named after the commit that repaired it.
They run on a CPU without anemoi: what talks to a cluster is replaced by a stub."""
import ast
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def test_a_failed_spectra_call_keeps_the_rest_of_a_ladder_rung():
    """bf24cbe: the block runs under `set -e`; the spectra transform fails, the other evaluators' results stay."""
    from eval.jobs import ladder
    prof = {"evaluators": f"storm_maps,{ladder.SPECTRA_EVALUATOR}", "host": "atos_ac", "card_id": "c", "budget": {"steps": "24"}}
    block = ladder.evaluate_block(prof, lane="o96_o320", evaldir=Path("/tmp/x"), step=1, overwrite=False)
    fake = f'python() {{ case "$*" in *{ladder.SPECTRA_EVALUATOR}*) return 1;; esac; }}\nsrun() {{ python "$@"; }}\n'
    r = subprocess.run(["bash", "-c", f"set -euo pipefail\n{fake}{block}\necho REACHED"], capture_output=True, text=True, check=False)
    assert "REACHED" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("cls,stream", [("ai", "enfo"), ("rd", "enfo"), ("od", "enfo")])
def test_the_quaver_name_fits_its_database_column(cls, stream):
    """7a18fa2: varchar(20), with a suffix of 3."""
    from eval.evaluators.quaver.runner import _vstream_base
    assert len(_vstream_base({"class_": cls, "stream": stream, "expver": "0001"}) + "_ob") <= 20


def test_one_process_has_a_default_group(monkeypatch):
    """ef1d2a5: checkpoints that shard edges call collectives with no group, also in a single process."""
    from eval.predict import model_loader
    for k in ("SLURM_PROCID", "SLURM_LOCALID", "SLURM_NTASKS", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(k, raising=False)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    try:
        model_loader.setup_distributed(types.SimpleNamespace(device="cpu", num_gpus_per_model=1))
        torch.distributed.all_reduce(torch.ones(1))
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@pytest.mark.parametrize("second", ["graph_data", "task"])
def test_the_datamodule_gets_what_its_stack_expects(monkeypatch, second):
    """8bb3787: older stacks take (config, graph_data), task-based ones (config, task)."""
    from manual_inference import checkpoints
    seen = {}
    ns: dict = {"seen": seen}
    exec(f"class DM:\n    def __init__(self, config, {second}):\n        seen['got'] = {second}\n", ns)   # noqa: S102
    name = "anemoi.training.data.datamodule"
    for part in ("anemoi", "anemoi.training", "anemoi.training.data", name):
        monkeypatch.setitem(sys.modules, part, types.ModuleType(part))
    for cls in ("DownscalingAnemoiDatasetsDataModule", "AnemoiDatasetsDataModule"):
        setattr(sys.modules[name], cls, ns["DM"])
    checkpoints.get_datamodule({}, "graph", task="the task")
    assert seen["got"] == {"graph_data": "graph", "task": "the task"}[second]


@pytest.mark.parametrize("root", ["/leonardo_work/DestE_340_25/ai-ml/datasets/", "/e/data1/jureap-data/ai-ml/datasets/",
                                  "/e/data1/jureap-data/ecmwf/ai-ml/datasets/"])
def test_the_dataset_roots_of_leonardo_and_jupiter_have_a_place_on_atos(root):
    """6b27e5a: a checkpoint trained on the third root could not be read on Atos."""
    from manual_inference.config import DATASET_PATH_REWRITE_PREFIXES
    assert any((root + "x.zarr").startswith(a) for a, _ in DATASET_PATH_REWRITE_PREFIXES)


@pytest.mark.parametrize("south,north", [(35, 60), (-60, -35), (-20, -5)])
def test_a_map_box_lies_inside_its_projection(south, north):
    """5df8dbb: the default Lambert cone cuts everything south of 30 S."""
    ccrs = pytest.importorskip("cartopy.crs")
    from shapely.geometry import Point

    from eval.plotting.maps import select_projection
    proj = select_projection(140.0, 170.0, south, north)
    lon, lat = np.meshgrid([140.0, 155.0, 170.0], [south, (south + north) / 2, north])
    xyz = proj.transform_points(ccrs.PlateCarree(), lon, lat).reshape(-1, 3)
    assert np.isfinite(xyz).all()
    assert all(proj.domain.buffer(1.0).contains(Point(x, y)) for x, y, _ in xyz)


def test_prepml_never_waits_for_an_answer(monkeypatch, tmp_path):
    """a494681: without --force the launch hung on a question. dcea6d4: prepml's own Python client fails outside its venv."""
    from eval.predict import prepml
    calls = []

    def run(cmd, **kw):
        calls.append([str(c) for c in cmd])
        return types.SimpleNamespace(returncode=0, stdout="complete", stderr="")
    monkeypatch.setattr(prepml.subprocess, "run", run)
    prepml._launch_prepml(tmp_path / "c.yaml", "abcd")
    assert "--force" in next(c for c in calls if "inference" in c)
    prepml._wait_for_prepml("abcd", timeout=1)
    assert "status" in calls[-1]


def test_acceptance_fails_on_a_missing_file(tmp_path, capsys):
    """1f4d03f: a part that ran and lost a table was listed and accepted."""
    from eval.final_battery import acceptance
    ref, new = next(p for p in acceptance.PAIRS if p[0].endswith("ratios.csv"))
    support, out = tmp_path / "support", tmp_path / "out"
    for r, _ in acceptance.PAIRS:
        (support / r).parent.mkdir(parents=True, exist_ok=True)
        (support / r).write_text("a,b\nx,1.0\n")
    (out / new).parent.mkdir(parents=True)
    assert acceptance.main([str(out), str(support)]) != 0, capsys.readouterr().out


def test_the_wind_kit_finds_a_store_date_kept_as_seconds():
    """e0265ba: numpy 2 refuses np.datetime64(np.int64(...), "s"). The kit is a script, so its function is cut out."""
    tree = ast.parse((ROOT / "eval/final_battery/kits/wind/extract.py").read_text())
    ns: dict = {"np": np}
    exec(compile(ast.Module([n for n in tree.body if getattr(n, "name", "") == "find_row"], []), "extract", "exec"), ns)   # noqa: S102
    days = np.array(["2023-01-01", "2023-01-22"], "datetime64[s]")
    for dates in (days, days.astype("int64")):
        assert ns["find_row"]({"dates": dates}, "2023-01-22T00:00:00") == [1]
