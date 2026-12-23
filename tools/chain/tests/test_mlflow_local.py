"""Node-local MLflow store helper (tools/chain/mlflow_local.sh, 7 Dec 2026, thread "Fix the MN5 job start failures").
Runs the helper under bash with a fake srun / scontrol / hostname on PATH; no Slurm, no MLflow."""
import os
import subprocess
import tarfile
from pathlib import Path

HELPER = Path(__file__).resolve().parent.parent / "mlflow_local.sh"


def _fakebin(tmp_path, srun_rc=0, first_node="node1", host="node1"):
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    (b / "srun").write_text(
        "#!/bin/bash\n"
        f"[ {srun_rc} = 0 ] || exit {srun_rc}\n"
        "while [[ \"$1\" == --* ]]; do shift; done\n"
        "exec \"$@\"\n")
    (b / "scontrol").write_text(f"#!/bin/bash\necho {first_node}\necho node2\n")
    (b / "hostname").write_text(f"#!/bin/bash\necho {host}\n")
    real_timeout = subprocess.run(["bash", "-c", "command -v timeout"], capture_output=True, text=True).stdout.strip()
    (b / "timeout").write_text(
        "#!/bin/bash\n"
        "if [[ \"${MLL_TEST_TIMEOUT_FAIL:-0}\" == 1 ]]; then exit 124; fi\n"
        f"exec {real_timeout} \"$@\"\n")
    for f in b.iterdir():
        f.chmod(0o755)
    return b


def _run(tmp_path, script, **kw):
    env = dict(os.environ)
    env.update({"PATH": f"{_fakebin(tmp_path, **kw)}:{os.environ['PATH']}", "SLURM_JOB_ID": "4242",
                "SLURM_NNODES": "2", "SLURM_JOB_NODELIST": "node[1-2]", "USER": "t",
                "MLFLOW_LOCAL_ROOT": str(tmp_path / "local"), "MLFLOW_LOCAL_SYNC_S": "1"})
    full = f"set -euo pipefail\nsource {HELPER}\n{script}\n"
    return subprocess.run(["bash", "-c", full], capture_output=True, text=True, env=env, timeout=120)


def _store(tmp_path):
    g = tmp_path / "gpfs" / "logs" / "mlflow"
    (g / "123" / "parentrun" / "params").mkdir(parents=True)
    (g / "123" / "meta.yaml").write_text("exp\n")
    (g / "123" / "parentrun" / "meta.yaml").write_text("run\n")
    (g / "123" / "parentrun" / "params" / "a").write_text("1")
    return g


def test_seed_sync_and_final_copy_back(tmp_path):
    g = _store(tmp_path)
    r = _run(tmp_path, f"""
mlflow_local_begin {g}
echo "LOCAL=$MLFLOW_LOCAL ACTIVE=$MLFLOW_LOCAL_ACTIVE"
test -f "$MLFLOW_LOCAL/123/parentrun/params/a"
mkdir -p "$MLFLOW_LOCAL/123/child/metrics"; echo "1 0.5 0" > "$MLFLOW_LOCAL/123/child/metrics/loss"
sleep 3
test -f {g}/123/child/metrics/loss && echo SYNCED
echo "2 0.4 1" >> "$MLFLOW_LOCAL/123/child/metrics/loss"
mlflow_local_end
mlflow_local_end
""")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"LOCAL={tmp_path}/local/mlflow_4242 ACTIVE=1" in r.stdout
    assert "SYNCED" in r.stdout
    assert (g / "123" / "child" / "metrics" / "loss").read_text().count("\n") == 2
    assert r.stdout.count("final copy-back") == 1
    assert not (tmp_path / "gpfs" / "logs" / "mlflow_tars").exists()


def test_final_copy_timeout_writes_tar_and_next_seed_extracts_it(tmp_path):
    g = _store(tmp_path)
    r = _run(tmp_path, f"""
MLFLOW_LOCAL_SYNC_S=3600
mlflow_local_begin {g}
mkdir -p "$MLFLOW_LOCAL/123/child/params"; echo x > "$MLFLOW_LOCAL/123/child/params/p"
export MLL_TEST_TIMEOUT_FAIL=1
mlflow_local_end
""")
    assert r.returncode == 0, r.stdout + r.stderr
    tar = g.parent / "mlflow_tars" / "4242.tar"
    assert tar.exists() and "full store in" in r.stdout
    assert not (g / "123" / "child").exists()
    with tarfile.open(tar) as t:
        assert "./123/child/params/p" in t.getnames()
    # next job: seed from tar + store
    r2 = _run(tmp_path, f"""
SLURM_JOB_ID=4343
mlflow_local_begin {g}
test -f "$MLFLOW_LOCAL/123/child/params/p" && test -f "$MLFLOW_LOCAL/123/parentrun/params/a" && echo SEEDED
mlflow_local_end
""")
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "SEEDED" in r2.stdout
    assert (g / "123" / "child" / "params" / "p").exists()   # healed into the GPFS store


def test_seed_failure_falls_back_to_gpfs(tmp_path):
    g = _store(tmp_path)
    r = _run(tmp_path, f"""
mlflow_local_begin {g}
echo "LOCAL=$MLFLOW_LOCAL ACTIVE=$MLFLOW_LOCAL_ACTIVE"
mlflow_local_end
""", srun_rc=3)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"LOCAL={g} ACTIVE=0" in r.stdout and "seeding the node-local store failed" in r.stdout


def test_batch_host_not_first_node_falls_back(tmp_path):
    g = _store(tmp_path)
    r = _run(tmp_path, f"""
mlflow_local_begin {g}
echo "LOCAL=$MLFLOW_LOCAL ACTIVE=$MLFLOW_LOCAL_ACTIVE"
""", host="node2")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"LOCAL={g} ACTIVE=0" in r.stdout


def test_off_switch(tmp_path):
    g = _store(tmp_path)
    r = _run(tmp_path, f"""
MLFLOW_LOCAL_OFF=1
mlflow_local_begin {g}/
echo "LOCAL=$MLFLOW_LOCAL"
mlflow_local_end
""")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"LOCAL={g}\n" in r.stdout


def test_reseed_copies_first_node_runs(tmp_path):
    g = _store(tmp_path)
    r = _run(tmp_path, f"""
mlflow_local_begin {g}
mkdir -p "$MLFLOW_LOCAL/123/newrun/params"; echo y > "$MLFLOW_LOCAL/123/newrun/params/q"
other={tmp_path}/othernode; mkdir -p "$other"
MLFLOW_LOCAL_SAVE="$MLFLOW_LOCAL"
mlflow_local_reseed
ls {g}_tars
mlflow_local_end
""")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "reseeded 2 node(s)" in r.stdout
    assert (g.parent / "mlflow_tars" / "reseed" / "4242.tar").exists()
    assert not list((g.parent / "mlflow_tars").glob("*.tar"))   # never picked up by the seed's glob
