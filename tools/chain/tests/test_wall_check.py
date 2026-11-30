"""Segment wall check (decision-rate plan R2, 30 Nov 2026): warn when a chain segment is shorter than its cluster allows."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import chain_state  # noqa: E402
from test_chain_next import _drain, _env, _submit  # noqa: E402,F401


@pytest.mark.parametrize("t,h", [("12:00:00", 12), ("2-00:00:00", 48), ("1-12:00:00", 36), ("48:00:00", 48),
                                 ("90", 1.5), ("30:00", 0.5), ("3-00:00:00", 72), ("UNLIMITED", None), ("", None)])
def test_slurm_hours(t, h):
    assert chain_state.slurm_hours(t) == h


@pytest.mark.parametrize("cluster,t,qos,level", [
    ("ag", "12:00:00", "ng", "warn"), ("ag", "2-00:00:00", "ng", "ok"), ("ac", "24:00:00", "ng", "warn"),
    ("ac", "48:00:00", "ng", "ok"), ("jupiter", "12:00:00", "", "ok"), ("jupiter", "1-00:00:00", "", "warn"),
    ("jupiter", "06:00:00", "", "warn"), ("mn5", "2-00:00:00", "acc_ehpc", "warn"), ("mn5", "3-00:00:00", "acc_ehpc", "ok"),
    ("leonardo", "24:00:00", "normal", "ok"), ("leonardo", "24:00:00", "boost_qos_lprod", "warn"),
    ("leonardo", "4-00:00:00", "boost_qos_lprod", "ok"), ("elsewhere", "12:00:00", "", "unknown"),
    ("ag", "", "ng", "unknown")])
def test_wall_verdict(cluster, t, qos, level):
    assert chain_state.wall_verdict(cluster, t, qos)[0] == level


def test_short_arm_that_fits_is_ok(tmp_path, monkeypatch):
    assert chain_state.wall_verdict("ag", "14:00:00", "ng", need_hours=13.5)[0] == "ok"
    assert chain_state.wall_verdict("ag", "14:00:00", "ng", need_hours=20)[0] == "warn"
    assert chain_state.wall_verdict("jupiter", "1-00:00:00", "", need_hours=5)[0] == "warn"   # the cap still holds
    assert chain_state.main(["wall-check", "--cluster", "ag", "--time-limit", "14:00:00", "--need-hours", "10",
                             "--strict"]) == 0
    monkeypatch.setenv("CHAIN_WALL_NEED_H", "10")
    assert chain_state.main(["wall-check", "--cluster", "ag", "--time-limit", "14:00:00", "--strict"]) == 0


def test_job_file_time_and_strict(tmp_path):
    job = tmp_path / "seg.sbatch"
    job.write_text("#!/bin/bash\n#SBATCH --qos=ng\n#SBATCH --time=12:00:00\nexec true\n")
    assert chain_state.sbatch_time(str(job)) == "12:00:00"
    assert chain_state.main(["wall-check", "--cluster", "ag", "--job-file", str(job)]) == 0
    assert chain_state.main(["wall-check", "--cluster", "ag", "--job-file", str(job), "--strict"]) == chain_state.REFUSE
    job.write_text("#!/bin/bash\n#SBATCH -t 2-00:00:00\nexec true\n")
    assert chain_state.main(["wall-check", "--cluster", "ag", "--job-file", str(job), "--strict"]) == 0


@pytest.fixture
def slurm(tmp_path):
    d = tmp_path / "slurm"
    (d / "jobs").mkdir(parents=True)
    return d


@pytest.mark.parametrize("cluster,tl,sps,warned", [("ag", "12:00:00", "", True), ("ag", "2-00:00:00", "", False),
                                                   ("jupiter", "12:00:00", "", False),
                                                   ("ag", "12:00:00", "2.4", False),       # 2000 steps x 2.4 s fits
                                                   ("ag", "00:30:00", "2.4", True)])      # 1.3 h does not
def test_chain_next_logs_short_wall(tmp_path, slurm, cluster, tl, sps, warned):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _submit(slurm, root, 2000)
    ran = _drain(slurm, SLURM_CLUSTER_NAME=cluster, FAKE_TIMELIMIT=tl, CHAIN_SEC_PER_STEP=sps)
    assert all(rc == 0 for rc in ran.values()) and len(ran) == 3   # the warning never stops the chain
    log = (root / "CHAIN.log").read_text()
    assert ("wall WARNING" in log) == warned
