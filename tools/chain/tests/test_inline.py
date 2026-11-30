"""Inline read (chain_reads.py "inline"): SCREEN-TC in the training allocation. The background pass stops training
at a registered export (SIGTERM), the body runs the screen, then relaunches training from last.ckpt. Fake Slurm."""
import json
import os
import time
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import test_reads as tr
from test_reads import slurm  # noqa: F401  (fixture)

HERE = Path(__file__).resolve().parent
import chain_reads  # noqa: E402
import chain_state  # noqa: E402

JOB = HERE / "toy_inline_job.sh"
CMD = HERE / "toy_inline_cmd.sh"
FAST = dict(CHAIN_READS_EVERY="1", TOY_STEP_S="0.02", TOY_EXPORT_EVERY="100")


def _register(root, **inline_over):
    il = {"steps": [200], "cmd": [str(CMD), "{workdir}", "{step}", "{export}"], "budget_s": 600,
          "timeout_s": 60, "restart_margin_s": 60, "quiet_s": 0, "gpus": 32}
    il.update(inline_over)
    reg = tr._register(root, steps=[200], min_age_s=0)
    reg["inline"] = il
    (root / "CHAIN.reads").write_text(json.dumps(reg))
    return reg


def _start(slurm, root, end, **extra):  # noqa: F811
    import subprocess
    r = subprocess.run(["sbatch", "--parsable", str(JOB), str(root), str(end)], env=tr._env(slurm, **extra),
                       capture_output=True, text=True, check=True)
    return int(r.stdout.strip())


def _train_log(root):
    return [l.split() for l in (root / "TRAIN.log").read_text().splitlines()]


def _init(tmp_path):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    return root


def _wall(s):
    return str(time.time() + s)


def test_pause_screen_resume(tmp_path, slurm):  # noqa: F811
    root = _init(tmp_path)
    _register(root)
    _start(slurm, root, 400)
    ran = tr._drain(slurm, CHAIN_READS_END_EPOCH=_wall(36000), **FAST)
    assert set(ran.values()) == {"COMPLETED"} and len(ran) == 1  # only the segment: no read job queued
    v = (root / "VERDICT").read_text()
    assert "step=200 SCREEN FLAG: toy step 200 WORTH A FULL ROW inline job=" in v
    for k in ("export_t=", "pause_t=", "flag_t=", "inline_s=", "gpu_h="):
        assert k in v
    log = _train_log(root)
    kinds = [l[0] for l in log]
    assert kinds.count("start") == 2 and "killed" in kinds and kinds[-1] == "end" and log[-1][1] == "400"
    restart = [int(l[1]) for l in log if l[0] == "start"][1]
    assert restart >= 200  # resumed from last.ckpt at or after the export
    seen = (root / "reads" / "step_200" / "inline" / "seen.txt").read_text()
    assert "train_pid_files=0" in seen  # the screen ran while no training was registered as running
    m = json.loads((root / ".chain_reads" / "step_200").read_text())
    assert m["state"] == "inline_done" and m["pause_t"] < m["start_t"]
    assert not list((root / ".chain_reads").glob("pause_*"))
    assert chain_state.checkpoint_step(str(root / "run1" / "last.ckpt")) == 400


def test_failed_screen_writes_no_flag_and_falls_back(tmp_path, slurm):  # noqa: F811
    root = _init(tmp_path)
    _register(root)
    (root / "reads").mkdir()
    (root / "reads" / "FAIL_inline").touch()
    _start(slurm, root, 400)
    ran = tr._drain(slurm, CHAIN_READS_END_EPOCH=_wall(36000), **FAST)
    assert set(ran.values()) == {"COMPLETED"} and len(ran) == 5  # segment + read, score, verdict, record
    v = (root / "VERDICT").read_text().splitlines()
    assert "NO FLAG inline failed (rc=1" in v[0] and "fallback to the ordinary read stages" in v[0]
    assert "VERDICT toy step 200: PASS" in v[1]
    assert _train_log(root)[-1][:2] == ["end", "400"]  # training went on


def test_timeout_falls_back(tmp_path, slurm):  # noqa: F811
    root = _init(tmp_path)
    _register(root, timeout_s=1)
    _start(slurm, root, 400)
    tr._drain(slurm, CHAIN_READS_END_EPOCH=_wall(36000), TOY_INLINE_S="30", **FAST)
    assert "NO FLAG inline failed (rc=None timeout 1 s" in (root / "VERDICT").read_text()


def test_short_wall_defers_to_next_segment(tmp_path, slurm):  # noqa: F811
    root = _init(tmp_path)
    _register(root, budget_s=600)
    _start(slurm, root, 400)
    tr._drain(slurm, CHAIN_READS_END_EPOCH=_wall(60), TOY_SEG_END="300", **FAST)  # 60 s left < 600 s budget
    assert not (root / "VERDICT").exists()
    m = json.loads((root / ".chain_reads" / "step_200").read_text())
    assert m["state"] == "inline_pending"
    assert "inline DEFERRED" in (root / "CHAIN.log").read_text()
    assert "killed" not in [l[0] for l in _train_log(root)]
    _start(slurm, root, 400)  # next segment, full wall: screen first, then training
    tr._drain(slurm, CHAIN_READS_END_EPOCH=_wall(36000), **FAST)
    assert "step=200 SCREEN FLAG" in (root / "VERDICT").read_text()
    log = _train_log(root)
    assert [l[0] for l in log].count("start") == 2 and log[-1][:2] == ["end", "400"]
    t_flag = os.stat(str(root / "reads" / "step_200" / "inline" / "FLAG")).st_mtime
    assert t_flag < float(log[[l[0] for l in log].index("start", 1)][2])  # screen before the second start


def test_pool_or_overlap_chain_is_refused(tmp_path, slurm):  # noqa: F811
    root = _init(tmp_path)
    _register(root)
    (root / "CHAIN.pool").write_text("")
    _start(slurm, root, 400)
    ran = tr._drain(slurm, CHAIN_READS_END_EPOCH=_wall(36000), **FAST)
    assert len(ran) == 5  # ordinary stages
    assert "inline steps [200] use the ordinary stages: overlap/pool chain" in (root / "CHAIN.log").read_text()
    assert "killed" not in [l[0] for l in _train_log(root)]
    assert "SCREEN FLAG" not in (root / "VERDICT").read_text()


def test_login_pass_never_submits_inline_step(tmp_path, monkeypatch):
    root = _init(tmp_path)
    _register(root)
    tr._export(root, 200)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert chain_reads.scan(str(root)) == []
    assert not (root / ".chain_reads" / "step_200").exists()


def test_kill_guard(tmp_path, monkeypatch):
    root = _init(tmp_path)
    reg = _register(root, quiet_s=180)
    reg = chain_reads.load(str(root))
    tr._export(root, 200)
    chain_state.main(["log", "--root", str(root), "x"])
    m = json.loads((root / "CHAIN.json").read_text()) if (root / "CHAIN.json").exists() else None
    import zipfile, io, pickle
    run = root / "run1"
    if m is not None:
        m["run_id"] = "run1"
        (root / "CHAIN.json").write_text(json.dumps(m))

    def last(step, age):
        buf = io.BytesIO(); pickle.dump({"global_step": step}, buf, protocol=2)
        with zipfile.ZipFile(str(run / "last.ckpt"), "w") as zf:
            zf.writestr("archive/data.pkl", buf.getvalue())
        t = time.time() - age; os.utime(str(run / "last.ckpt"), (t, t))
    if chain_reads._run_id(str(root)) != "run1":
        pytest.skip("manifest layout differs")
    last(100, 600)
    ok, why = chain_reads.resumable_ready(str(root), reg, 200)
    assert not ok and "< 200" in why
    last(200, 10)
    ok, why = chain_reads.resumable_ready(str(root), reg, 200)
    assert not ok and "younger" in why
    last(200, 600)
    (run / "anemoi-by_step-epoch_000-step_000300.ckpt").write_bytes(b"x")  # a save in progress
    ok, why = chain_reads.resumable_ready(str(root), reg, 200)
    assert not ok and "being written" in why
    t = time.time() - 600
    os.utime(str(run / "anemoi-by_step-epoch_000-step_000300.ckpt"), (t, t))
    assert chain_reads.resumable_ready(str(root), reg, 200) == (True, "")


def test_timeout_plus_margin_must_fit_budget(tmp_path):
    root = _init(tmp_path)
    _register(root, budget_s=600, timeout_s=600, restart_margin_s=60)
    with pytest.raises(chain_reads.Bad, match="restart_margin_s"):
        chain_reads.load(str(root))
    _register(root, budget_s=600, timeout_s=540, restart_margin_s=60)
    assert chain_reads.load(str(root))["inline"]["timeout_s"] == 540
    (root / "CHAIN.reads").write_text(json.dumps(dict(json.loads((root / "CHAIN.reads").read_text()),
                                                      inline={"cmd": [str(CMD)]})))
    il = chain_reads.load(str(root))["inline"]  # defaults are consistent
    assert il["timeout_s"] + il["restart_margin_s"] <= il["budget_s"]


def test_failed_kill_leaves_no_pause(tmp_path, monkeypatch):
    root = _init(tmp_path)
    _register(root)
    tr._export(root, 200)
    reg = chain_reads.load(str(root))
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    monkeypatch.setenv("CHAIN_READS_END_EPOCH", _wall(36000))
    monkeypatch.setattr(chain_reads, "resumable_ready", lambda *a, **k: (True, ""))
    (root / ".chain_reads").mkdir(exist_ok=True)
    (root / ".chain_reads" / "train_77.pid").write_text("999999999\n")  # no such process: kill fails
    chain_reads.scan(str(root))
    m = json.loads((root / ".chain_reads" / "step_200").read_text())
    assert m["state"] == "inline_pending" and "kill_failed" in m
    assert not (root / ".chain_reads" / "pause_77").exists()
    assert not chain_reads.was_paused(str(root))
