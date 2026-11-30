#!/usr/bin/env python3
"""After an outage: resubmit every chain that has no job left, and push our other pending jobs behind them.

Why (30 Nov 2026, Jupiter cooling outage of 27 Nov): when a cluster comes back, the restart of N chains was N
hand-built sbatch lines found in N notes. This does it in one read-only pass plus one apply, on the login node:

    chain_rearm.py scan  --search <dir> [--search <dir> ...] [--root <ckpt_root> ...]      # read-only table
    chain_rearm.py apply --search <dir> ... [--nice-others 100]                            # resubmit + nice

Per chain root (a folder with CHAIN.json):
    STOPPED   CHAIN.stop exists                               -> nothing
    DONE      last.ckpt step >= the last end_step in CHAIN.log -> nothing
    LIVE      a pending or running job of the user runs the chain's command -> nothing
    OLD       CHAIN.log untouched for more than --active-days (default 7): an abandoned chain or smoke -> nothing
    REARM     none of the above                               -> apply: sbatch the chain's own job file once
              (no dependency; chain_next queues the rest; never a fresh start: chain_resolve decides on disk)
    UNKNOWN   no way to know the job file                      -> listed for a person
The job file comes from <root>/CHAIN.cmd (written by chain_next since 30 Nov 2026: submit dir, then command) or,
for older chains, from the last "next queued job=J" / job id in CHAIN.log via
`sacct -j J -X -n -P -o WorkDir,SubmitLine` (dependency options dropped).
--nice-others N: every PENDING job of the user that is not a chain's command gets `scontrol update nice=N`, so
training chains take the first nodes that come back. Never cancels anything. Python 3.6, stdlib only.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_state as cs  # noqa: E402

_END_RE = re.compile(r" end_step=(\d+)")
_JOB_RE = re.compile(r"(?:next queued job=|job=)(\d+)")
_DROP_WITH_ARG = {"-d", "--dependency", "--begin", "-b"}
_DROP_PREFIX = ("--dependency=", "--begin=", "--parsable", "-d")


def _run(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    out, err = p.communicate()
    return p.returncode, out, err


def find_roots(search, extra):
    roots = set(os.path.abspath(r) for r in extra)
    for d in search:
        for dirpath, dirnames, filenames in os.walk(d):
            depth = dirpath[len(d):].count(os.sep)
            if cs.MANIFEST in filenames:
                roots.add(os.path.abspath(dirpath))
                dirnames[:] = []  # run folders below a root hold checkpoints, not other chains
                continue
            if depth >= 6:
                dirnames[:] = []
            dirnames[:] = [x for x in dirnames if not x.startswith(".") and x not in ("mlflow", "plots", "logs")]
    return sorted(roots)


def last_end_step(root):
    path = os.path.join(root, cs.LOG)
    end = None
    if os.path.isfile(path):
        with open(path) as fh:
            for line in fh:
                if " resolve action=" in line:
                    m = _END_RE.search(line)
                    if m:
                        end = int(m.group(1))
    return end


def last_job_id(root):
    path = os.path.join(root, cs.LOG)
    jid = None
    if os.path.isfile(path):
        with open(path) as fh:
            for line in fh:
                for m in _JOB_RE.finditer(line):
                    if m.group(1) != "local":
                        jid = m.group(1)
    return jid


def clean_submit_words(words):
    """sbatch arguments of a SubmitLine without dependency/begin/parsable options."""
    if words and os.path.basename(words[0]) == "sbatch":
        words = words[1:]
    out, skip = [], False
    for w in words:
        if skip:
            skip = False
            continue
        if w in _DROP_WITH_ARG:
            skip = True
            continue
        if w.startswith(_DROP_PREFIX) and w not in ("-D",):
            continue
        out.append(w)
    return out


def script_of(words, workdir):
    """The job script among sbatch arguments: the first word that is a file (relative to workdir)."""
    for w in words:
        if w.startswith("-"):
            continue
        path = w if os.path.isabs(w) else os.path.join(workdir, w)
        if os.path.isfile(path):
            return os.path.normpath(path)
    return ""


def job_command(root):
    """(workdir, [sbatch args...], command string as squeue %o shows it) or None."""
    cmd_file = os.path.join(root, "CHAIN.cmd")
    if os.path.isfile(cmd_file):
        with open(cmd_file) as fh:
            lines = fh.read().splitlines()
        if len(lines) >= 2 and lines[1].strip():
            return lines[0], shlex.split(lines[1]), lines[1].strip()
    jid = last_job_id(root)
    if not jid:
        return None
    rc, out, _ = _run(["sacct", "-j", jid, "-X", "-n", "-P", "-o", "WorkDir,SubmitLine"])
    if rc != 0 or not out.strip():
        return None
    workdir, _, submit = out.strip().splitlines()[0].partition("|")
    words = clean_submit_words(shlex.split(submit))
    if not words:
        return None
    return workdir, words, script_of(words, workdir)


def user_jobs():
    """[(jobid, state, command)] of the user's pending and running jobs."""
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    rc, out, err = _run(["squeue", "-h", "-u", user, "-t", "PENDING,RUNNING", "-o", "%i|%T|%o"])
    if rc != 0:
        raise RuntimeError("squeue failed: " + err.strip())
    jobs = []
    for line in out.splitlines():
        parts = line.split("|", 2)
        if len(parts) == 3:
            jobs.append((parts[0], parts[1], parts[2].strip()))
    return jobs


def classify(root, jobs, active_days=7.0):
    if os.path.exists(os.path.join(root, cs.STOP)):
        return "STOPPED", "", None
    log = os.path.join(root, cs.LOG)
    age_d = (time.time() - os.path.getmtime(log)) / 86400.0 if os.path.isfile(log) else None
    if age_d is None or age_d > active_days:
        return "OLD", "CHAIN.log untouched for {} days".format("?" if age_d is None else int(age_d)), None
    m = cs._read_manifest(root)
    step = None
    run_id = m.get("run_id")
    if not run_id:
        runs = [r for r in cs.runs_with_checkpoints(root) if r not in set(m.get("ignored_runs", []))]
        run_id = runs[0] if len(runs) == 1 else None
    if run_id:
        last = os.path.join(root, run_id, "last.ckpt")
        if os.path.isfile(last):
            try:
                step = cs.checkpoint_step(last)
            except Exception:
                step = None
    end = last_end_step(root)
    info = "step={} end={}".format(step, end)
    if step is not None and end is not None and step >= end:
        return "DONE", info, None
    jc = job_command(root)
    if jc is None:
        return "UNKNOWN", info + " (no CHAIN.cmd, no job id in CHAIN.log)", None
    workdir, words, command = jc
    script = script_of(words, workdir)
    for jid, state, cmd in jobs:
        first = cmd.split()[0] if cmd else ""
        if cmd == command or first == command or (script and first == script):
            return "LIVE", "{} job {} {}".format(info, jid, state), jc
    return "REARM", info, jc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=("scan", "apply"))
    p.add_argument("--search", action="append", default=[], help="folder to search for CHAIN.json (repeatable)")
    p.add_argument("--root", action="append", default=[], help="a chain root (repeatable)")
    p.add_argument("--active-days", type=float, default=7.0,
                   help="chains whose CHAIN.log is older are OLD (abandoned), never rearmed (default 7)")
    p.add_argument("--nice-others", type=int, default=0, help="apply: nice for pending jobs that are not chains")
    a = p.parse_args(argv)
    roots = find_roots([os.path.abspath(s) for s in a.search], a.root)
    jobs = user_jobs()
    chain_cmds = set()
    rows = []
    for r in roots:
        try:
            state, info, jc = classify(r, jobs, a.active_days)
        except Exception as e:
            state, info, jc = "UNKNOWN", "error {!r}".format(e), None
        if jc:
            chain_cmds.add(jc[2])
            sc = script_of(jc[1], jc[0])
            if sc:
                chain_cmds.add(sc)
        rows.append((r, state, info, jc))
    for r, state, info, jc in rows:
        line = "{:8s} {} {}".format(state, r, info)
        if state == "REARM":
            line += " | cd {} && sbatch {}".format(jc[0], " ".join(shlex.quote(w) for w in jc[1]))
        print(line)
        if a.mode == "apply" and state == "REARM":
            rc, out, err = _run(["bash", "-c", "cd {} && sbatch --parsable {}".format(
                shlex.quote(jc[0]), " ".join(shlex.quote(w) for w in jc[1]))])
            msg = "rearm sbatch rc={} job={} {}".format(rc, out.strip(), err.strip())
            print("  " + msg)
            try:
                cs._log(r, msg)
            except OSError:
                pass
    if a.mode == "apply" and a.nice_others:
        for jid, state, cmd in jobs:
            first = cmd.split()[0] if cmd else ""
            if state == "PENDING" and cmd not in chain_cmds and first not in chain_cmds:
                rc, _, err = _run(["scontrol", "update", "jobid=" + jid, "nice={}".format(a.nice_others)])
                print("nice {} job {} rc={} {}".format(a.nice_others, jid, rc, err.strip()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
