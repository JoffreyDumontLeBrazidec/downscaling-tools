"""Read on export (chain_reads.py): the training segment submits the pre-registered read stages of a step when its
export lands (afterok between stages, a record job afterany writes <root>/VERDICT).

Fake Slurm (fake_slurm/) plus a driver that honours afterok / afterany and --kill-on-invalid-dep, and runs both job
files and --wrap commands. No torch needed.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import chain_reads  # noqa: E402
import chain_state  # noqa: E402

JOB = HERE / "toy_reads_job.sh"
STAGE = HERE / "toy_stage.sh"


def _jobs(slurm):
    out = {}
    for f in sorted((slurm / "jobs").glob("*"), key=lambda p: int(p.name)):
        out[int(f.name)] = dict(line.split("=", 1) for line in f.read_text().splitlines())
    return out


def _set_state(slurm, jid, state):
    f = slurm / "jobs" / str(jid)
    f.write_text("".join("state={}\n".format(state) if l.startswith("state=") else l + "\n"
                         for l in f.read_text().splitlines()))


def _env(slurm, **extra):
    env = dict(os.environ, FAKE_SLURM_DIR=str(slurm), CHAIN_PY=sys.executable, TOY_CHAIN_TOOLS=str(HERE.parent),
               PATH="{}:{}".format(HERE / "fake_slurm", os.environ["PATH"]), USER="tester", CHAIN_PREFLIGHT="0")
    env.pop("SLURM_JOB_ID", None)
    env.update(extra)
    return env


ENDED = ("COMPLETED", "FAILED", "CANCELLED")


def _drain(slurm, max_jobs=60, partial=False, **extra):
    """Run pending jobs whose dependency is met, oldest first; afterok on a failed job cancels the dependent when it
    was submitted with --kill-on-invalid-dep=yes. Returns {job id: final state}."""
    ran = {}
    for _ in range(max_jobs):
        jobs = _jobs(slurm)
        ready = None
        for j, d in jobs.items():
            if d["state"] != "PENDING":
                continue
            dep = d["dependency"]
            if not dep:
                ready = j
                break
            kind, ids = dep.split(":", 1)
            states = [jobs[int(i)]["state"] for i in ids.split(":")]
            if not all(s in ENDED for s in states):
                continue
            if kind == "afterok" and any(s != "COMPLETED" for s in states):
                if "--kill-on-invalid-dep=yes" in d.get("opts", ""):
                    _set_state(slurm, j, "CANCELLED")
                    ran[j] = "CANCELLED"
                    ready = "again"
                    break
                continue  # stays pending for ever (DependencyNeverSatisfied)
            ready = j
            break
        if ready is None:
            return ran
        if ready == "again":
            continue
        d = jobs[ready]
        _set_state(slurm, ready, "RUNNING")
        cmd = d["command"]
        argv = ["bash", "-c", cmd[len("wrap:"):]] if cmd.startswith("wrap:") else ["bash"] + cmd.split()
        r = subprocess.run(argv, env=_env(slurm, SLURM_JOB_ID=str(ready), SLURM_SUBMIT_DIR=d["submit_dir"], **extra),
                           cwd=d["submit_dir"], capture_output=True, text=True, timeout=120)
        st = "COMPLETED" if r.returncode == 0 else "FAILED"
        _set_state(slurm, ready, st)
        ran[ready] = st
    if partial:
        return ran
    raise AssertionError("queue did not drain in {} jobs".format(max_jobs))


@pytest.fixture
def slurm(tmp_path):
    d = tmp_path / "slurm"
    (d / "jobs").mkdir(parents=True)
    return d


def _register(root, **over):
    reg = {
        "tag": "TOY",
        "steps": [1000, 3000],
        "stages": [
            {"name": "read", "job": str(STAGE), "args": ["read", "{workdir}", "{step}", "{export}"],
             "sbatch": ["--time=01:00:00", "--partition=gpu"]},
            {"name": "score", "job": str(STAGE), "args": ["score", "{workdir}", "{step}"]},
            {"name": "verdict", "wrap": "bash {} verdict {{workdir}} {{step}}".format(STAGE),
             "sbatch": ["--partition=cpu"]},
        ],
        "sbatch_retry_wait_s": 0,
    }
    reg.update(over)
    reg = {k: v for k, v in reg.items() if v is not None}
    (root / "CHAIN.reads").write_text(json.dumps(reg))
    return reg


def _start(slurm, root, end, **extra):
    r = subprocess.run(["sbatch", "--parsable", str(JOB), str(root), str(end)], env=_env(slurm, **extra),
                       capture_output=True, text=True, check=True)
    return int(r.stdout.strip())


def test_chain_submits_reads_and_writes_verdicts(tmp_path, slurm):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _register(root)
    _start(slurm, root, 3000)
    ran = _drain(slurm)
    assert set(ran.values()) == {"COMPLETED"}
    verdict = (root / "VERDICT").read_text().splitlines()
    assert len(verdict) == 2
    assert "tag=TOY step=1000 VERDICT toy step 1000: PASS" in verdict[0]
    assert "tag=TOY step=3000 VERDICT toy step 3000: PASS" in verdict[1]
    # step 2000 was not registered: its export exists, nothing was read
    assert (root / "run1" / "inference-ema2000-anemoi-by_step-epoch_000-step_002000.ckpt").exists()
    assert not (root / "reads" / "step_2000").exists()
    jobs = _jobs(slurm)
    reads = {j: d for j, d in jobs.items() if "toy_stage.sh" in d["command"] or "chain_reads.py" in d["command"]}
    assert len(reads) == 8  # 2 steps x (read, score, verdict, record)
    for j, d in reads.items():
        assert d["leaked_job_id"] == ""  # the segment's SLURM_* variables were not passed on
        if " read " in d["command"]:
            assert d["dependency"] == "" and "--partition=gpu" in d["opts"]
            assert "--job-name=TOY_read_" in d["opts"] and "/logs/%x-%j.out" in d["opts"]
        elif " score " in d["command"] or "verdict" in d["command"] and "chain_reads.py" not in d["command"]:
            assert d["dependency"] == "afterok:{}".format(j - 1) and "--kill-on-invalid-dep=yes" in d["opts"]
        else:
            assert d["dependency"] == "afterany:{}:{}:{}".format(j - 3, j - 2, j - 1)
            assert "--kill-on-invalid-dep=no" in d["opts"]
            assert "--partition=cpu" in d["opts"]  # record job takes the last stage's options
    stages = (root / "reads" / "step_1000" / "stages.txt").read_text()
    assert "export=" + str(root / "run1" / "inference-ema2000-anemoi-by_step-epoch_000-step_001000.ckpt") in stages
    assert "cwd=" + str(root / "reads" / "step_1000") in stages
    for s in (1000, 3000):
        m = json.loads((root / ".chain_reads" / "step_{}".format(s)).read_text())
        assert m["state"] == "recorded" and m["verdict"] is True
    # the step-3000 export is written by the last segment: found by the final pass of that segment, which then
    # queued a successor that exits done
    assert "reads: step 3000 submitted" in (root / "CHAIN.log").read_text()


def test_failed_stage_cancels_the_rest_and_records_no_verdict(tmp_path, slurm):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _register(root, steps=[1000])
    (root / "reads").mkdir()
    (root / "reads" / "FAIL_score").touch()
    _start(slurm, root, 1000)
    ran = _drain(slurm)
    assert sorted(ran.values()).count("CANCELLED") == 1 and "FAILED" in ran.values()
    v = (root / "VERDICT").read_text()
    assert "step=1000 NO VERDICT" in v and "read=" in v and "score=" in v and "verdict=" in v


def test_export_not_ready_is_not_taken(tmp_path):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _register(root, steps=[1000])
    (root / "run1").mkdir()
    p = root / "run1" / "inference-ema2000-anemoi-by_step-epoch_000-step_001000.ckpt"
    p.write_bytes(b"PK\x03\x04 partial file")  # a zip being written: no central directory yet
    t = time.time() - 600
    os.utime(str(p), (t, t))
    assert chain_reads.scan(str(root), dry=True) == []
    ok, why = chain_reads.export_ready(str(p), 180)
    assert not ok and "zip" in why
    import zipfile
    with zipfile.ZipFile(str(p), "w") as zf:
        zf.writestr("a", "b")
    assert not chain_reads.export_ready(str(p), 180)[0]  # fresh mtime: too young
    os.utime(str(p), (t, t))
    assert chain_reads.scan(str(root), dry=True) == [1000]


def _export(root, step, run="run1"):
    import zipfile
    (root / run).mkdir(exist_ok=True)
    p = root / run / "inference-ema2000-anemoi-by_step-epoch_000-step_{:06d}.ckpt".format(step)
    with zipfile.ZipFile(str(p), "w") as zf:
        zf.writestr("a", "b")
    t = time.time() - 600
    os.utime(str(p), (t, t))
    return p


def test_each_step_once_and_max_per_pass(tmp_path, slurm, monkeypatch):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _register(root, steps=None, every=1000, to=5000)
    for s in (1000, 2000, 3000):
        _export(root, s)
    for k, v in _env(slurm).items():
        monkeypatch.setenv(k, v)
    assert chain_reads.scan(str(root)) == [1000, 2000]  # max_per_pass 2: a late registration does not flood
    assert chain_reads.scan(str(root)) == [3000]
    assert chain_reads.scan(str(root)) == []
    assert len(_jobs(slurm)) == 12


def test_sbatch_failure_on_first_stage_retries_next_pass(tmp_path, slurm, monkeypatch):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _register(root, steps=[1000], sbatch_retries=1)
    _export(root, 1000)
    for k, v in _env(slurm).items():
        monkeypatch.setenv(k, v)
    (slurm / "sbatch_fail").touch()
    assert chain_reads.scan(str(root)) == []
    assert not (root / ".chain_reads" / "step_1000").exists()
    assert "stage read NOT submitted" in (root / "CHAIN.log").read_text()
    (slurm / "sbatch_fail").unlink()
    assert chain_reads.scan(str(root)) == [1000]


def test_no_registration_changes_nothing(tmp_path, slurm):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _start(slurm, root, 2000)
    ran = _drain(slurm)
    assert len(ran) == 3 and set(ran.values()) == {"COMPLETED"}  # 0->1000->2000, then done
    assert not (root / "VERDICT").exists() and not (root / ".chain_reads").exists()


@pytest.mark.parametrize("over,msg", [
    ({"stages": [{"name": "read", "job": "read.sbatch"}]}, "absolute path"),
    ({"stages": [{"name": "read", "wrap": "echo {stepp}"}]}, "unknown placeholder"),
    ({"stages": [{"name": "read", "wrap": "echo", "sbatch": ["--dependency=afterok:1"]}]}, "do not set --dependency"),
    ({"steps": None, "every": 1000}, "needs 'to'"),
    ({"tag": ""}, "'tag'"),
])
def test_bad_registration_is_refused(tmp_path, over, msg, capsys):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _register(root, **over)
    assert chain_reads.main(["check", "--root", str(root)]) == 3
    assert msg in capsys.readouterr().out
    assert chain_reads.main(["scan", "--root", str(root)]) == 3  # a pass refuses loudly, never crashes the body


def test_background_loop_submits_during_training(tmp_path, slurm):
    """The export of step 1000 lands while the segment still trains (toy sleeps 4 s after it): the loop (every 1 s)
    submits it before training ends, not only at the segment's end."""
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _register(root, steps=[1000])
    _start(slurm, root, 2000)
    _drain(slurm, max_jobs=1, partial=True, CHAIN_READS_EVERY="1", TOY_SLEEP="4", TOY_INC="2000", TOY_EXPORT_EVERY="1000")
    m = json.loads((root / ".chain_reads" / "step_1000").read_text())
    assert m["state"] == "submitted"
    end = [float(l.split()[2]) for l in (root / "TRAIN.log").read_text().splitlines() if l.startswith("end")][0]
    sub = [l for l in (root / "CHAIN.log").read_text().splitlines() if "reads: step 1000 submitted" in l]
    assert sub
    import calendar
    t_sub = calendar.timegm(time.strptime(sub[0].split()[0], "%Y-%m-%dT%H:%M:%SZ"))
    assert t_sub <= end + 1


def test_parallel_stages_with_after(tmp_path, slurm, monkeypatch):
    """Two independent reads ("after": []) run side by side; the score waits for both; record waits for all."""
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _register(root, steps=[1000], stages=[
        {"name": "p1", "job": str(STAGE), "args": ["p1", "{workdir}", "{step}"]},
        {"name": "p2", "job": str(STAGE), "args": ["p2", "{workdir}", "{step}"], "after": []},
        {"name": "verdict", "job": str(STAGE), "args": ["verdict", "{workdir}", "{step}"], "after": ["p1", "p2"]},
    ])
    _export(root, 1000)
    for k, v in _env(slurm).items():
        monkeypatch.setenv(k, v)
    assert chain_reads.scan(str(root)) == [1000]
    jobs = _jobs(slurm)
    ids = sorted(jobs)
    assert [jobs[i]["dependency"] for i in ids] == [
        "", "", "afterok:{}:{}".format(ids[0], ids[1]), "afterany:{}:{}:{}".format(ids[0], ids[1], ids[2])]
    ran = _drain(slurm)
    assert set(ran.values()) == {"COMPLETED"}
    assert "step=1000 VERDICT toy step 1000: PASS" in (root / "VERDICT").read_text()


def test_after_must_name_earlier_stages(tmp_path, capsys):
    root = tmp_path / "chain"
    chain_state.main(["init", "--root", str(root)])
    _register(root, stages=[{"name": "a", "wrap": "echo", "after": ["b"]}, {"name": "b", "wrap": "echo"}])
    assert chain_reads.main(["check", "--root", str(root)]) == 3
    assert "EARLIER stages" in capsys.readouterr().out
