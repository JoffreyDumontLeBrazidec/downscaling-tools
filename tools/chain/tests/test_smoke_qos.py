"""smoke_qos.py: smokes on the debug QOS, and no chain gated on a smoke in the normal QOS (fake scontrol/sacct/sbatch)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TOOL = HERE.parent / "smoke_qos.py"
sys.path.insert(0, str(HERE.parent))
import smoke_qos  # noqa: E402


def run(*args, env=None):
    return subprocess.run([sys.executable, str(TOOL)] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, env=env)


@pytest.fixture
def fake(tmp_path):
    """Fake Slurm: jobs/<id> holds 'STATE QOS'; scontrol/sacct read it, sbatch logs its argv and prints an id."""
    b = tmp_path / "bin"
    b.mkdir()
    (tmp_path / "jobs").mkdir()
    (b / "scontrol").write_text('#!/bin/bash\nf="$FAKE/jobs/$4"; [[ -f $f ]] || { echo "Invalid job id" >&2; exit 1; }\n'
                                'read s q < "$f"; echo "JobId=$4 JobName=x JobState=$s Reason=None QOS=$q Partition=p"\n')
    (b / "sacct").write_text('#!/bin/bash\nexit 0\n')
    (b / "sbatch").write_text('#!/bin/bash\necho "$@" > "$FAKE/sbatch.argv"; echo 777\n')
    for f in b.iterdir():
        f.chmod(0o755)
    env = dict(os.environ, FAKE=str(tmp_path), PATH="{}:{}".format(b, os.environ["PATH"]))
    return tmp_path, env


def job(tmp, jid, state, qos):
    (tmp / "jobs" / str(jid)).write_text("{} {}\n".format(state, qos))


@pytest.mark.parametrize("t,m", [("30", 30), ("00:45:00", 45), ("1:30:00", 90), ("2:00", 2), ("1-00:00:00", 1440),
                                 ("0-02", 120)])
def test_minutes(t, m):
    assert smoke_qos.minutes(t) == m


def test_flags_per_cluster():
    r = run("flags", "--cluster", "leonardo", "--nodes", "2", "--time", "00:30:00")
    assert r.returncode == 0 and r.stdout.split() == ["--partition=boost_usr_prod", "--qos=boost_qos_dbg",
                                                      "--time=00:30:00"]
    assert run("flags", "--cluster", "mn5", "--time", "01:40:00").stdout.split()[0] == "--qos=acc_debug"
    assert run("flags", "--cluster", "ag").stdout.split() == ["--qos=dg"]


def test_flags_refuses_what_does_not_fit():
    r = run("flags", "--cluster", "leonardo", "--time", "00:45:00")
    assert r.returncode == 1 and "45 min > 30 min" in r.stderr
    r = run("flags", "--cluster", "ag", "--nodes", "8")
    assert r.returncode == 1 and "8 nodes > 2" in r.stderr
    assert run("flags", "--cluster", "jupiter").returncode == 2


def test_check_job(tmp_path):
    ok = tmp_path / "ok.sbatch"
    ok.write_text("#!/bin/bash\n#SBATCH --qos=acc_debug\n#SBATCH --nodes=2\n#SBATCH -t 01:00:00\nsrun x\n")
    assert run("check-job", str(ok), "--cluster", "mn5").returncode == 0
    bad = tmp_path / "bad.sbatch"
    bad.write_text("#!/bin/bash\n#SBATCH --qos=acc_ehpc\n#SBATCH --nodes=2\n#SBATCH --time=01:00:00\n")
    r = run("check-job", str(bad), "--cluster", "mn5")
    assert r.returncode == 1 and "acc_ehpc" in r.stdout
    leo = tmp_path / "leo.sbatch"
    leo.write_text("#SBATCH --partition=boost_usr_prod\n#SBATCH -q boost_qos_dbg\n#SBATCH --time=01:00:00\n")
    r = run("check-job", str(leo), "--cluster", "leonardo")
    assert r.returncode == 1 and "60 min > 30 min" in r.stdout
    noqos = tmp_path / "noqos.sbatch"
    noqos.write_text("#SBATCH --time=00:20:00\n")
    assert run("check-job", str(noqos), "--cluster", "ag").returncode == 1


def test_gate(fake):
    tmp, env = fake
    job(tmp, 1, "PENDING", "acc_ehpc")
    job(tmp, 2, "PENDING", "acc_debug")
    job(tmp, 3, "COMPLETED", "acc_ehpc")
    r = run("gate", "1", env=env)
    assert r.returncode == 1 and "REFUSED" in r.stdout
    assert run("gate", "2", "3", env=env).returncode == 0
    assert run("gate", "2", "1", env=env).returncode == 1
    assert run("gate", "99", env=env).returncode == 2


def test_sbatch_after(fake):
    tmp, env = fake
    job(tmp, 5, "RUNNING", "dg")
    r = run("sbatch-after", "5", "--", "--qos=ng", "chain.sbatch", env=env)
    assert r.returncode == 0 and r.stdout.strip() == "777"
    assert (tmp / "sbatch.argv").read_text().split() == ["--dependency=afterok:5", "--kill-on-invalid-dep=yes",
                                                          "--qos=ng", "chain.sbatch"]
    (tmp / "sbatch.argv").unlink()
    job(tmp, 6, "PENDING", "ng")
    r = run("sbatch-after", "6", "--", "chain.sbatch", env=env)
    assert r.returncode == 1 and not (tmp / "sbatch.argv").exists()
    assert run("sbatch-after", "5", "--", "--dependency=afterany:1", "x", env=env).returncode == 2
