#!/usr/bin/env python3
"""Repair what a killed segment leaves behind, before the next segment resolves (outage-proof chains).

Why (26-27 Nov 2026, Jupiter): a cluster-wide outage kills the running segment mid-write. Its afterany successor
starts later on a dirty state and dies in seconds, and the chain then ends with nobody watching:
  - MLflow: the killed job left NUL bytes as the last line of metrics/lr-AdamW; MLflow refused the run and the
    successor 3121944 died 30 s after start (ledger 156).
  - checkpoint: a save cut by the outage leaves a last.ckpt that is not a readable zip; chain_resolve then refuses
    and no successor is queued.

    chain_preflight.py repair --root <ckpt_root> [--mlflow-dir <dir>]

MLflow: in each metrics, params and tags file of the chain's run (<mlflow-dir>/<experiment>/<run_id>/), lines that
hold NUL bytes or do not parse are dropped; the original goes to <run>/preflight_backup_<UTC>/ first. Default
mlflow dirs: <root>/../logs/mlflow, <root>/../outputs/*/logs/mlflow, <root>/../../outputs/*/logs/mlflow. Nothing is touched when every line parses.
Checkpoint: if <root>/<run_id>/last.ckpt cannot be read (broken zip, no integer global_step) it is renamed
last.ckpt.broken_<UTC> and the newest other full training checkpoint of the run (one that holds optimizer_states)
becomes last.ckpt (hard link, else copy). The resume then starts from that step; the step guard checks it. If no
good checkpoint exists, nothing is changed and chain_resolve refuses as before.
Every action is logged in CHAIN.log. Exit 0 always unless the arguments are wrong: a preflight problem must never
stop a segment that could train. Python 3.6, stdlib only.
"""
import argparse
import glob
import os
import shutil
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_state as cs  # noqa: E402

MLFLOW_SUBDIRS = ("metrics", "params", "tags")


def _stamp():
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _ok_line(sub, line):
    if not line.strip():
        return False
    if sub == "metrics":
        parts = line.split()
        if len(parts) != 3:
            return False
        try:
            int(parts[0])
            float(parts[1])
            int(parts[2])
        except ValueError:
            return False
    return True


def repair_mlflow_run(run_dir, log):
    """Drop NUL / unparsable lines in the run's metric, param and tag files. Returns the files fixed."""
    fixed = []
    backup = None
    for sub in MLFLOW_SUBDIRS:
        for path in sorted(glob.glob(os.path.join(run_dir, sub, "**"), recursive=True)):
            if not os.path.isfile(path):
                continue
            with open(path, "rb") as fh:
                raw = fh.read()
            if sub != "metrics" and b"\x00" not in raw:
                continue  # params/tags hold free text: only NUL bytes count as damage
            lines = raw.split(b"\n")
            trailing = raw.endswith(b"\n")
            if trailing:
                lines = lines[:-1]
            keep = []
            for b in lines:
                if b"\x00" in b:
                    continue
                try:
                    s = b.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if sub == "metrics" and not _ok_line(sub, s):
                    continue
                keep.append(b)
            if len(keep) == len(lines):
                continue
            if backup is None:
                backup = os.path.join(run_dir, "preflight_backup_" + _stamp())
            dst = os.path.join(backup, os.path.relpath(path, run_dir))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(path, dst)
            tmp = path + ".preflight_tmp"
            with open(tmp, "wb") as fh:
                fh.write(b"\n".join(keep) + (b"\n" if keep else b""))
            os.replace(tmp, path)
            fixed.append(path)
            log("preflight mlflow: {} dropped {} bad line(s) of {} (backup {})".format(
                os.path.relpath(path, run_dir), len(lines) - len(keep), len(lines), backup))
    return fixed


def _full_ckpt_step(path):
    """global_step of a full training checkpoint (with optimizer_states), else None."""
    try:
        with zipfile.ZipFile(path) as zf:
            pkl = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
            if len(pkl) != 1:
                return None
            with zf.open(pkl[0]) as fh:
                obj = cs._StubUnpickler(fh).load()
    except Exception:  # broken zip, truncated pickle, I/O error: not usable
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("global_step"), int):
        return None
    if "optimizer_states" not in obj:
        return None
    return obj["global_step"]


def repair_last_ckpt(run_dir, log):
    """If last.ckpt is unreadable, put the newest good full checkpoint in its place. Returns the new step or None."""
    last = os.path.join(run_dir, "last.ckpt")
    if not os.path.isfile(last):
        return None
    if _full_ckpt_step(last) is not None:
        return None
    try:
        cs.checkpoint_step(last)
        readable = True
    except Exception:
        readable = False
    if readable:
        return None  # readable but not "full" (no optimizer_states key): leave it, the guard decides
    cands = []
    for p in glob.glob(os.path.join(run_dir, "*.ckpt")):
        if os.path.basename(p) == "last.ckpt" or not os.path.isfile(p):
            continue
        step = _full_ckpt_step(p)
        if step is not None:
            cands.append((step, os.path.getmtime(p), p))
    if not cands:
        log("preflight ckpt: last.ckpt UNREADABLE and no good full checkpoint in {}: nothing changed".format(run_dir))
        return None
    step, _, good = max(cands)
    broken = last + ".broken_" + _stamp()
    os.rename(last, broken)
    try:
        os.link(good, last)
        how = "hard link"
    except OSError:
        shutil.copy2(good, last)
        how = "copy"
    log("preflight ckpt: last.ckpt UNREADABLE, moved to {}; last.ckpt = {} of {} (step {})".format(
        os.path.basename(broken), how, os.path.basename(good), step))
    return step


def _sole_run(root, m):
    """Run id of a chain whose manifest records none yet (adopted at the next resolve): the only run there."""
    ignored = set(m.get("ignored_runs", []))
    runs = [r for r in cs.runs_with_checkpoints(root) if r not in ignored]
    return runs[0] if len(runs) == 1 else None


def mlflow_run_dirs(root, run_id, mlflow_dir=None):
    """<mlflow>/<experiment>/<run_id> folders. Searched: the given dir, else <root>/../logs/mlflow and
    <root>/../../outputs/*/logs/mlflow and <root>/../outputs/*/logs/mlflow (sandbox layouts seen on Jupiter)."""
    if mlflow_dir:
        bases = [mlflow_dir]
    else:
        up1, up2 = os.path.dirname(root), os.path.dirname(os.path.dirname(root))
        bases = [os.path.join(up1, "logs", "mlflow")]
        bases += glob.glob(os.path.join(up1, "outputs", "*", "logs", "mlflow"))
        bases += glob.glob(os.path.join(up2, "outputs", "*", "logs", "mlflow"))
    found = []
    for b in bases:
        found += glob.glob(os.path.join(b, "*", run_id))
    return sorted(set(d for d in found if os.path.isdir(d)))


def cmd_repair(a):
    root = os.path.abspath(a.root)
    log = (lambda m: (cs._log(root, m), sys.stderr.write("[chain] " + m + "\n")))
    try:
        m = cs._read_manifest(root)
    except Exception as e:
        sys.stderr.write("[chain] preflight: no readable manifest in {} ({}); nothing done\n".format(root, e))
        return 0
    run_id = m.get("run_id") or _sole_run(root, m)
    if not run_id:
        return 0
    if os.path.exists(os.path.join(root, cs.STOP)):
        return 0
    try:
        repair_last_ckpt(os.path.join(root, run_id), log)
    except Exception as e:
        log("preflight ckpt: error {!r}; nothing changed".format(e))
    for run_dir in mlflow_run_dirs(root, run_id, a.mlflow_dir):
        try:
            repair_mlflow_run(run_dir, log)
        except Exception as e:
            log("preflight mlflow: error {!r} in {}; nothing more changed".format(e, run_dir))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("repair", help="fix MLflow files and an unreadable last.ckpt of the chain's run")
    s.add_argument("--root", required=True)
    s.add_argument("--mlflow-dir", default=None, help="default <root>/../logs/mlflow")
    a = p.parse_args(argv)
    if a.cmd != "repair":
        p.error("a command is required")
    return cmd_repair(a)


if __name__ == "__main__":
    sys.exit(main())
