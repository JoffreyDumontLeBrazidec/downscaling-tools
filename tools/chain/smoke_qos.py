#!/usr/bin/env python3
"""Smokes on the debug QOS, and no chain gated on a smoke in the normal QOS (launch skill step 16, 30 Nov 2026).

Why (docs `epics/misc/20261130_decision_rate.md`, s3 and s9): 258 of 4,098 GPU jobs since 15 Sep failed in their
first 15 minutes. A smoke on the debug QOS starts at once (AG dg n=83 median 0.0 h; Leonardo boost_qos_dbg n=177
median 0.0 h; MN5 acc_debug 4 of 4 within 5 s); on the normal QOS a job of 1 h or less waits a median of 3.3 h
on AG and 5.8 h on MN5. On MN5 a job held by a dependency earns no queue age: the Muon chain 49420556 lost 2.4 days
behind its afterok smoke 49420555, which itself waited 57 h in acc_ehpc.

    smoke_qos.py flags --cluster C [--nodes N] [--time HH:MM:SS]
        Prints the sbatch arguments that put a smoke on C's debug QOS (one per line, for `mapfile`).
        Exit 1 (reason on stderr) if the smoke does not fit the debug limits: split it or shorten it.
    smoke_qos.py check-job FILE [--cluster C]
        Lints a smoke job file's #SBATCH lines: debug QOS (and partition) of its cluster, wall and nodes inside the
        limits. Exit 0 pass, 1 fail.
    smoke_qos.py gate JOBID [JOBID ...] [--cluster C]
        Before `sbatch --dependency=afterok:<smoke>`: refuses (exit 1) if any listed job is still pending or running
        on a non-debug QOS. A finished job passes (afterok resolves at once). Exit 2 if Slurm cannot say.
    smoke_qos.py sbatch-after SMOKE_ID [--cluster C] -- <sbatch args ...>
        gate, then `sbatch --dependency=afterok:SMOKE_ID --kill-on-invalid-dep=yes <args>`; prints sbatch's output.
    smoke_qos.py limits
        Prints the table below.

Cluster: --cluster, else $SMOKE_QOS_CLUSTER, else the login host name (ag*, ac*, login*.leonardo / lrd*, glogin* /
alogin*, jp*/jupiter*). Python 3.6, stdlib only.
"""
import argparse
import os
import re
import socket
import subprocess
import sys

# Debug QOS per cluster. "measured" = what our own sacct shows was accepted / what sacctmgr returned; keep the
# source next to each number. Re-measure with: sacctmgr -nP show qos <name> format=Name,MaxWall,MaxTRESPU,MaxJobsPU,
# MaxSubmitPU,MaxTRES,Flags (docs decision-rate note s9).
DEBUG = {
    "ag": {
        "args": ["--qos=dg"],
        "qos": "dg", "partition": None,
        "max_wall_min": 60, "max_nodes": 2, "max_running": 1,
        "source": "AG sacctmgr 30 Nov: dg (partition gpu_debug) MaxWall 1 h, 2 nodes per job, priority 800 (ng 500); "
                  "1 running + 4 submitted per account (ecaifs, ecrdmomu)",
    },
    "ac": {
        "args": ["--qos=dg"],
        "qos": "dg", "partition": None,
        "max_wall_min": 60, "max_nodes": 2, "max_running": 1,
        "source": "AC sacctmgr 30 Nov: dg (partition gpu_debug) MaxWall 1 h, 2 nodes per job, priority 900 (ng 500); "
                  "1 running + 4 submitted per account",
    },
    "leonardo": {
        "args": ["--partition=boost_usr_prod", "--qos=boost_qos_dbg"],
        "qos": "boost_qos_dbg", "partition": "boost_usr_prod",
        "max_wall_min": 30, "max_nodes": 8, "max_running": 2,
        "source": "Leonardo sacctmgr 30 Nov: boost_qos_dbg MaxWall 30 min, 8 nodes / 32 GPUs per user, 2 running + "
                  "4 submitted per user, priority 80 (normal and boost_qos_lprod 40)",
    },
    "mn5": {
        "args": ["--qos=acc_debug"],
        "qos": "acc_debug", "partition": None,
        "max_wall_min": 120, "max_nodes": 8, "max_running": 1,
        "source": "MN5 sacctmgr 30 Nov: acc_debug MaxWall 2 h, 8 nodes, priority 10000 (acc_ehpc 100), MaxJobsPU 1 "
                  "and MaxSubmitPU 1 (queued + running together, DenyOnLimit)",
    },
    "jupiter": None,  # no debug QOS measured for our accounts (Jupiter down 27-30 Nov); see `flags` exit 2
}
DEBUG_QOS = {v["qos"] for v in DEBUG.values() if v}
FINISHED = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE",
            "PREEMPTED"}


def detect_cluster(explicit=None):
    c = explicit or os.environ.get("SMOKE_QOS_CLUSTER")
    if c:
        c = c.lower()
        if c not in DEBUG:
            raise SystemExit("smoke_qos: unknown cluster %r (known: %s)" % (c, ", ".join(sorted(DEBUG))))
        return c
    h = socket.gethostname().lower()
    for pat, name in ((r"^ag", "ag"), (r"^ac", "ac"), (r"leonardo|^lrd", "leonardo"), (r"^[ag]login", "mn5"),
                      (r"^jp|jupiter|jpbl", "jupiter")):
        if re.search(pat, h):
            return name
    raise SystemExit("smoke_qos: cannot tell the cluster from host %r; pass --cluster" % h)


def minutes(t):
    """Slurm time string -> minutes (MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS)."""
    t = t.strip()
    d = 0
    if "-" in t:
        d, t = t.split("-", 1)
        d = int(d)
        p = [int(x) for x in t.split(":")]
        p += [0] * (3 - len(p))
        h, m, s = p
    else:
        p = [int(x) for x in t.split(":")]
        if len(p) == 1:
            h, m, s = 0, p[0], 0
        elif len(p) == 2:
            h, m, s = 0, p[0], p[1]
        else:
            h, m, s = p
    return d * 1440 + h * 60 + m + s / 60.0


def fit(cluster, nodes, wall_min):
    """List of reasons the smoke does not fit the debug QOS (empty = fits)."""
    d = DEBUG[cluster]
    why = []
    if d is None:
        return ["%s: no debug QOS known for our accounts" % cluster]
    if wall_min is not None and wall_min > d["max_wall_min"]:
        why.append("wall %.0f min > %d min (%s)" % (wall_min, d["max_wall_min"], d["qos"]))
    if nodes is not None and nodes > d["max_nodes"]:
        why.append("%d nodes > %d (%s)" % (nodes, d["max_nodes"], d["qos"]))
    return why


def cmd_flags(a):
    c = detect_cluster(a.cluster)
    if DEBUG[c] is None:
        sys.stderr.write("smoke_qos: %s has no debug QOS known for our accounts; submit the smoke normally and do NOT "
                         "gate a chain on it\n" % c)
        return 2
    why = fit(c, a.nodes, minutes(a.time) if a.time else None)
    if why:
        sys.stderr.write("smoke_qos: smoke does not fit %s debug: %s\n" % (c, "; ".join(why)))
        return 1
    print("\n".join(DEBUG[c]["args"] + (["--time=" + a.time] if a.time else [])))
    return 0


def sbatch_lines(text):
    """{option: value} from #SBATCH lines (long and short forms)."""
    short = {"-q": "qos", "-p": "partition", "-t": "time", "-N": "nodes", "-A": "account"}
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*#SBATCH\s+(.*)", line)
        if not m:
            continue
        body = m.group(1).split("#", 1)[0].strip()
        m2 = re.match(r"--([\w-]+)(?:[= ]\s*(\S+))?", body)
        if m2:
            out[m2.group(1)] = m2.group(2) or ""
            continue
        m3 = re.match(r"(-[A-Za-z])\s*(\S+)", body)
        if m3 and m3.group(1) in short:
            out[short[m3.group(1)]] = m3.group(2)
    return out


def check_job_text(text, cluster):
    """List of failures for a smoke job body on cluster (empty = pass)."""
    o = sbatch_lines(text)
    d = DEBUG[cluster]
    if d is None:
        return []
    fails = []
    q = o.get("qos")
    if q != d["qos"]:
        fails.append("qos %s, smoke must use %s (launch skill step 16)" % (q or "(none: default normal class)", d["qos"]))
    if d["partition"] and o.get("partition") not in (None, d["partition"]):
        fails.append("partition %s, %s needs %s" % (o.get("partition"), d["qos"], d["partition"]))
    nodes = o.get("nodes")
    if nodes:
        nodes = int(nodes.split("-")[-1])
    fails += fit(cluster, nodes, minutes(o["time"]) if o.get("time") else None)
    if not o.get("time"):
        fails.append("no --time: the partition default may exceed the debug wall")
    return fails


def cmd_check_job(a):
    c = detect_cluster(a.cluster)
    with open(a.file) as fh:
        fails = check_job_text(fh.read(), c)
    if DEBUG[c] is None:
        print("smoke_qos check-job %s (%s): SKIP, no debug QOS known" % (a.file, c))
        return 0
    for f in fails:
        print("FAIL " + f)
    print("smoke_qos check-job %s (%s): %s" % (a.file, c, "FAIL" if fails else "PASS"))
    return 1 if fails else 0


def job_info(jid, scontrol="scontrol"):
    """(state, qos) of a job from `scontrol show job`; None if Slurm no longer knows it (sacct fallback)."""
    try:
        out = subprocess.run([scontrol, "show", "job", "-o", str(jid)], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode == 0 and "JobState=" in out.stdout:
        st = re.search(r"\bJobState=(\S+)", out.stdout)
        q = re.search(r"\bQOS=(\S+)", out.stdout)
        return (st.group(1) if st else "?", q.group(1) if q else "?")
    try:
        out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", str(jid), "--format=State,QOS"], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    line = out.stdout.strip().splitlines()[:1]
    if out.returncode != 0 or not line or "|" not in line[0]:
        return None
    st, q = line[0].split("|", 1)
    return (st.split()[0], q)


def gate(jids, cluster):
    """(rc, messages). rc 0 = a chain may wait on these jobs, 1 = refuse, 2 = unknown."""
    msgs, rc = [], 0
    for j in jids:
        info = job_info(j)
        if info is None:
            msgs.append("job %s: Slurm does not know it (no scontrol/sacct answer): refuse to guess" % j)
            rc = max(rc, 2)
            continue
        st, q = info
        if st in FINISHED:
            msgs.append("job %s %s (qos %s): finished, afterok resolves at once" % (j, st, q))
        elif q in DEBUG_QOS:
            msgs.append("job %s %s on debug qos %s: ok" % (j, st, q))
        else:
            msgs.append("job %s %s on NORMAL-class qos %s: REFUSED. A chain held behind it earns no queue age (MN5: "
                        "2.4 days lost, 26 Nov). Resubmit the smoke on the debug QOS (`smoke_qos.py flags`), or "
                        "submit the chain free (no dependency) and stop it with CHAIN.stop if the smoke fails."
                        % (j, st, q))
            rc = 1
    return rc, msgs


def cmd_gate(a):
    rc, msgs = gate(a.jobs, detect_cluster(a.cluster) if a.cluster else None)
    for m in msgs:
        print(m)
    print("smoke_qos gate: %s" % {0: "PASS", 1: "REFUSED", 2: "UNKNOWN"}[rc])
    return rc


def cmd_sbatch_after(a):
    args = a.sbatch_args[1:] if a.sbatch_args[:1] == ["--"] else a.sbatch_args
    if any(x.startswith("--dependency") or x == "-d" or x.startswith("-d") for x in args):
        sys.stderr.write("smoke_qos: do not pass --dependency yourself; sbatch-after adds afterok:%s\n" % a.smoke)
        return 2
    rc, msgs = gate([a.smoke], None)
    for m in msgs:
        sys.stderr.write(m + "\n")
    if rc:
        sys.stderr.write("smoke_qos sbatch-after: NOT submitted\n")
        return rc
    sb = os.environ.get("SMOKE_QOS_SBATCH", "sbatch")
    out = subprocess.run([sb, "--dependency=afterok:%s" % a.smoke, "--kill-on-invalid-dep=yes"] + args,
                         stdout=subprocess.PIPE, universal_newlines=True)
    sys.stdout.write(out.stdout)
    return out.returncode


def cmd_limits(a):
    for c in sorted(DEBUG):
        d = DEBUG[c]
        if d is None:
            print("%-9s no debug QOS known" % c)
        else:
            print("%-9s %-14s wall<=%3d min nodes<=%d running<=%s  %s" % (
                c, d["qos"], d["max_wall_min"], d["max_nodes"], d["max_running"] or "-", " ".join(d["args"])))
            print("%-9s   source: %s" % ("", d["source"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("flags"); p.add_argument("--cluster"); p.add_argument("--nodes", type=int)
    p.add_argument("--time"); p.set_defaults(fn=cmd_flags)
    p = sub.add_parser("check-job"); p.add_argument("file"); p.add_argument("--cluster"); p.set_defaults(fn=cmd_check_job)
    p = sub.add_parser("gate"); p.add_argument("jobs", nargs="+"); p.add_argument("--cluster"); p.set_defaults(fn=cmd_gate)
    p = sub.add_parser("sbatch-after"); p.add_argument("smoke"); p.add_argument("--cluster")
    p.add_argument("sbatch_args", nargs=argparse.REMAINDER); p.set_defaults(fn=cmd_sbatch_after)
    p = sub.add_parser("limits"); p.set_defaults(fn=cmd_limits)
    a = ap.parse_args(argv)
    if not getattr(a, "fn", None):
        ap.print_help()
        return 2
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
