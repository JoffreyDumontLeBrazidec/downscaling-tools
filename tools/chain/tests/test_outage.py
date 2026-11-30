"""Outage-proof chains (30 Nov 2026): chain_preflight repairs a killed segment's leftovers, chain_rearm restarts
chains whose queue was wiped. Fake Slurm as in test_chain_next.py."""
import io
import os
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import chain_preflight  # noqa: E402
import chain_state  # noqa: E402
from test_chain_next import JOB, _drain, _env, _jobs, _submit, slurm  # noqa: E402,F401

REARM = str(HERE.parent / "chain_rearm.py")


def _ckpt(path, step, full=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {"global_step": step}
    if full:
        d["optimizer_states"] = []
    buf = io.BytesIO()
    pickle.dump(d, buf, protocol=2)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())


def _declared(tmp_path, run="r1"):
    root = tmp_path / "ckpt"
    chain_state.main(["init", "--root", str(root)])
    _ckpt(root / run / "last.ckpt", 3000)
    chain_state._resolve(str(root), 10000)  # records run id
    return root


def test_mlflow_nul_line_dropped_and_backed_up(tmp_path):
    root = _declared(tmp_path)
    met = tmp_path / "logs" / "mlflow" / "123" / "r1" / "metrics" / "lr-AdamW"
    met.parent.mkdir(parents=True)
    met.write_bytes(b"1700000000 0.0001 1\n1700000001 0.0001 2\n\x00\x00\x00\x00")
    good = tmp_path / "logs" / "mlflow" / "123" / "r1" / "metrics" / "train_loss"
    good.write_bytes(b"1700000000 0.5 1\n")
    assert chain_preflight.main(["repair", "--root", str(root)]) == 0
    assert met.read_bytes() == b"1700000000 0.0001 1\n1700000001 0.0001 2\n"
    assert good.read_bytes() == b"1700000000 0.5 1\n"
    backups = list((met.parents[1]).glob("preflight_backup_*/metrics/lr-AdamW"))
    assert len(backups) == 1 and b"\x00" in backups[0].read_bytes()
    assert "preflight mlflow" in (root / "CHAIN.log").read_text()


def test_clean_run_untouched(tmp_path):
    root = _declared(tmp_path)
    met = tmp_path / "logs" / "mlflow" / "1" / "r1" / "metrics" / "x"
    met.parent.mkdir(parents=True)
    met.write_bytes(b"1 2.0 3\n")
    chain_preflight.main(["repair", "--root", str(root)])
    assert not list(met.parents[1].glob("preflight_backup_*"))
    assert "preflight" not in (root / "CHAIN.log").read_text()


def test_truncated_last_ckpt_falls_back_to_newest_good(tmp_path):
    root = _declared(tmp_path)
    run = root / "r1"
    _ckpt(run / "anemoi-by_step-step_2000.ckpt", 2000)
    _ckpt(run / "anemoi-by_step-step_2500.ckpt", 2500)
    _ckpt(run / "inference-last.ckpt", 2600, full=False)  # weights-only: never a resume point
    data = (run / "last.ckpt").read_bytes()
    (run / "last.ckpt").write_bytes(data[: len(data) // 2])  # cut mid-write
    chain_preflight.main(["repair", "--root", str(root)])
    assert chain_state.checkpoint_step(str(run / "last.ckpt")) == 2500
    assert list(run.glob("last.ckpt.broken_*"))
    out = chain_state._resolve(str(root), 10000)
    assert (out["CHAIN_ACTION"], out["CHAIN_EXPECT_STEP"]) == ("resume", "2500")


def test_truncated_last_ckpt_without_fallback_changes_nothing(tmp_path):
    root = _declared(tmp_path)
    last = root / "r1" / "last.ckpt"
    last.write_bytes(b"PK\x03\x04garbage")
    chain_preflight.main(["repair", "--root", str(root)])
    assert last.read_bytes() == b"PK\x03\x04garbage"
    assert "nothing changed" in (root / "CHAIN.log").read_text()


def _rearm(slurm, mode, *roots):
    args = [sys.executable, REARM, mode]
    for r in roots:
        args += ["--root", str(r)]
    return subprocess.run(args, env=_env(slurm), capture_output=True, text=True, check=True).stdout


def test_wiped_queue_rearm_restarts_chain(tmp_path, slurm):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _submit(slurm, root, 3000)
    _drain(slurm, max_jobs=1, partial=True)  # 0 -> 1000, successor queued, CHAIN.cmd written
    assert (root / "CHAIN.cmd").is_file()
    assert "LIVE" in _rearm(slurm, "scan", root)
    for jid, d in _jobs(slurm).items():  # outage: the queue is wiped
        if d["state"] == "PENDING":
            (slurm / "jobs" / str(jid)).unlink()
    out = _rearm(slurm, "scan", root)
    assert out.startswith("REARM") and "sbatch" in out
    n_before = len(_jobs(slurm))
    _rearm(slurm, "apply", root)
    assert len(_jobs(slurm)) == n_before + 1
    new = max(_jobs(slurm).items())[1]
    assert new["state"] == "PENDING" and new["dependency"] == ""
    ran = _drain(slurm)
    assert all(rc == 0 for rc in ran.values())
    assert chain_state.checkpoint_step(str(root / "run1" / "last.ckpt")) == 3000
    assert _rearm(slurm, "scan", root).startswith("DONE")


def test_stopped_chain_not_rearmed(tmp_path, slurm):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _submit(slurm, root, 3000)
    _drain(slurm, max_jobs=1, partial=True)
    (root / "CHAIN.stop").touch()
    for jid, d in _jobs(slurm).items():
        if d["state"] == "PENDING":
            (slurm / "jobs" / str(jid)).unlink()
    assert _rearm(slurm, "apply", root).startswith("STOPPED")
    assert all(d["state"] != "PENDING" for d in _jobs(slurm).values())


def test_clean_submit_words_drops_dependency():
    import chain_rearm
    w = chain_rearm.clean_submit_words(["sbatch", "--parsable", "--dependency=afterany:5", "-d", "afterok:6",
                                        "--begin=now+60", "-D", "/x", "job.sbatch", "a", "b"])
    assert w == ["-D", "/x", "job.sbatch", "a", "b"]


def test_script_of_skips_option_values_and_args(tmp_path):
    import chain_rearm
    (tmp_path / "job.sbatch").write_text("#!/bin/bash\n")
    assert chain_rearm.script_of(["-D", "/nonexistent", "job.sbatch", "a", "b"], str(tmp_path)) == \
        str(tmp_path / "job.sbatch")


def test_unrecorded_run_id_and_sandbox_mlflow_layout(tmp_path):
    """Jupiter layout: <sb>/chains/<name> root with run_id null, MLflow in <sb>/outputs/<tag>/logs/mlflow."""
    root = tmp_path / "sb" / "chains" / "c1"
    chain_state.main(["init", "--root", str(root)])
    _ckpt(root / "r9" / "last.ckpt", 500)
    met = tmp_path / "sb" / "outputs" / "tag" / "logs" / "mlflow" / "77" / "r9" / "metrics" / "lr"
    met.parent.mkdir(parents=True)
    met.write_bytes(b"1 0.1 1\n\x00\x00")
    chain_preflight.main(["repair", "--root", str(root)])
    assert met.read_bytes() == b"1 0.1 1\n"


def test_old_abandoned_chain_not_rearmed(tmp_path, slurm):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _submit(slurm, root, 3000)
    _drain(slurm, max_jobs=1, partial=True)
    for jid, d in _jobs(slurm).items():
        if d["state"] == "PENDING":
            (slurm / "jobs" / str(jid)).unlink()
    old = 1_000_000_000
    os.utime(root / "CHAIN.log", (old, old))
    assert _rearm(slurm, "apply", root).startswith("OLD")
    assert all(d["state"] != "PENDING" for d in _jobs(slurm).values())
