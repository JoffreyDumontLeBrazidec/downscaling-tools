#!/usr/bin/env python3
"""Decide what a training segment does from the run's state on disk, never from a submit-time variable.

Why (2026-10-09): on Atos `SBATCH_EXPORT=NONE` dropped `WK_MODE=resume` / `PL_MODE=resume` given in front of
`sbatch`, the job files fell back on their default (warm start from the donor), and weight decay 0 trained a
donor restart for hours. Any chain whose mode comes from the submitter can do this on any cluster. Here the
mode is read from the checkpoint folder of the run, and every ambiguous state refuses instead of guessing.

The chain's checkpoint root (the folder that holds one sub-folder per run id, `<root>/<run_id>/last.ckpt`)
carries a manifest `CHAIN.json`, written once on the login node:

    chain_state.py init  --root R --note "fork from donor 12dcefea"    # a new chain (no run yet)
    chain_state.py adopt --root R --run-id X                           # an existing run (live chain, moved run)

Each segment, inside the job, before training:

    eval "$(chain_state.py resolve --root R --end-step N)"   # sets CHAIN_ACTION, CHAIN_RUN_ID, CHAIN_EXPECT_STEP

    fresh   no run yet: start from the body's own start (donor / fork); the guard expects step 0
    resume  resume run CHAIN_RUN_ID from its last.ckpt; the guard expects step CHAIN_EXPECT_STEP
    done    the run's last.ckpt is at or past N: exit 0 without training

and after training `chain_state.py record --root R` records the run id and fails if a second run appeared.

A chain may also submit its own successor (on-demand segments, `chain_next` in chain_segment.sh) instead of a
pre-submitted series: `chain_state.py next-check --root R` says whether a successor may be submitted (exit 3 when
the chain has stalled or carries a stop file). A file `CHAIN.stop` in the root makes every segment exit 0 at once.
Refusals exit 3 with the reason on stderr. Python 3.6 compatible (the Atos login nodes), stdlib only.
"""
import argparse
import json
import os
import pickle
import re
import sys
import time
import zipfile

MANIFEST = "CHAIN.json"
LOG = "CHAIN.log"
STOP = "CHAIN.stop"
REFUSE = 3


class Refuse(Exception):
    pass


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _log(root, line):
    job = os.environ.get("SLURM_JOB_ID", "local")
    host = os.uname()[1].split(".")[0]
    with open(os.path.join(root, LOG), "a") as fh:
        fh.write("{} job={} host={} {}\n".format(_now(), job, host, line))


def _read_manifest(root):
    path = os.path.join(root, MANIFEST)
    if not os.path.isfile(path):
        raise Refuse(
            "no {} in {}: this folder is not a declared chain. For a new chain run "
            "'chain_state.py init --root {}'; for an existing or moved run, "
            "'chain_state.py adopt --root {} --run-id <id>'. Refusing rather than guessing a start.".format(
                MANIFEST, root, root, root
            )
        )
    with open(path) as fh:
        return json.load(fh)


def _write_manifest(root, manifest):
    path = os.path.join(root, MANIFEST)
    tmp = path + ".tmp.{}".format(os.getpid())
    with open(tmp, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def runs_with_checkpoints(root):
    """Run folders under root that hold any checkpoint, as {run_id: has_last_ckpt}."""
    found = {}
    if not os.path.isdir(root):
        return found
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d) or name.startswith("."):
            continue
        ckpts = [f for f in os.listdir(d) if f.endswith(".ckpt")]
        if ckpts:
            found[name] = os.path.isfile(os.path.join(d, "last.ckpt"))
    return found


# ── global_step from a Lightning checkpoint without torch and without loading tensors ──────────────────


class _Stub(object):
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return _Stub()

    # list- and dict-like classes are rebuilt with APPENDS / SETITEMS
    def append(self, item):
        pass

    def extend(self, items):
        pass

    def __setitem__(self, key, value):
        pass


class _StubUnpickler(pickle.Unpickler):
    """Reads the checkpoint dict, replacing every non-builtin class and every tensor by a stub."""

    _SAFE = {("collections", "OrderedDict"), ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "slice")}

    def find_class(self, module, name):
        if (module, name) in self._SAFE:
            return pickle.Unpickler.find_class(self, module, name)
        return _Stub

    def persistent_load(self, pid):
        return None


def checkpoint_step(path):
    """The `global_step` stored in a Lightning checkpoint (torch zip format)."""
    with zipfile.ZipFile(path) as zf:
        pkl = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if len(pkl) != 1:
            raise Refuse("{}: expected one data.pkl in the checkpoint archive, found {}".format(path, len(pkl)))
        with zf.open(pkl[0]) as fh:
            obj = _StubUnpickler(fh).load()
    if not isinstance(obj, dict) or not isinstance(obj.get("global_step"), int):
        raise Refuse("{}: no integer global_step in the checkpoint".format(path))
    return obj["global_step"]


# ── commands ───────────────────────────────────────────────────────────────────────────────────────────


def cmd_init(a):
    os.makedirs(a.root, exist_ok=True)
    if os.path.exists(os.path.join(a.root, MANIFEST)):
        raise Refuse("{} already exists in {}: this chain is declared; nothing to init".format(MANIFEST, a.root))
    existing = sorted(runs_with_checkpoints(a.root))
    if existing and not a.ignore_existing:
        raise Refuse(
            "{} already holds runs with checkpoints ({}). To continue one of them use 'adopt --run-id'; to start a "
            "new run beside them (e.g. a fork of one of them) pass --ignore-existing.".format(a.root, ", ".join(existing))
        )
    manifest = {"version": 1, "created": _now(), "note": a.note, "run_id": None, "ignored_runs": existing}
    _write_manifest(a.root, manifest)
    _log(a.root, "init note={!r} ignored_runs={}".format(a.note, existing))
    print("chain declared in {} (no run yet; ignored runs: {})".format(a.root, existing or "none"))


def cmd_adopt(a):
    last = os.path.join(a.root, a.run_id, "last.ckpt")
    if not os.path.isfile(last):
        raise Refuse("cannot adopt {}: {} does not exist".format(a.run_id, last))
    step = checkpoint_step(last)
    path = os.path.join(a.root, MANIFEST)
    if os.path.exists(path):
        m = _read_manifest(a.root)
        if m.get("run_id") not in (None, a.run_id):
            raise Refuse("{} already records run {}; refusing to switch it to {}".format(path, m["run_id"], a.run_id))
    else:
        m = {"version": 1, "created": _now(), "note": a.note, "run_id": None, "ignored_runs": []}
    others = sorted(r for r in runs_with_checkpoints(a.root) if r != a.run_id)
    m["run_id"] = a.run_id
    m["ignored_runs"] = sorted(set(m.get("ignored_runs", [])) | set(others))
    _write_manifest(a.root, m)
    _log(a.root, "adopt run_id={} step={} ignored_runs={}".format(a.run_id, step, m["ignored_runs"]))
    print("chain {} now continues run {} (last.ckpt at step {}; ignored runs: {})".format(
        a.root, a.run_id, step, m["ignored_runs"] or "none"))


def _resolve(root, end_step):
    m = _read_manifest(root)
    if os.path.exists(os.path.join(root, STOP)):
        return {"CHAIN_ACTION": "stopped", "CHAIN_RUN_ID": m.get("run_id") or "", "CHAIN_EXPECT_STEP": "",
                "CHAIN_LAST_CKPT": ""}
    ignored = set(m.get("ignored_runs", []))
    runs = {r: has_last for r, has_last in runs_with_checkpoints(root).items() if r not in ignored}
    run_id = m.get("run_id")

    if run_id is None:
        if not runs:
            return {"CHAIN_ACTION": "fresh", "CHAIN_RUN_ID": "", "CHAIN_EXPECT_STEP": "0", "CHAIN_LAST_CKPT": ""}
        if len(runs) > 1:
            raise Refuse("{} holds {} runs and the manifest records none ({}): which one is the chain is not "
                         "decidable; adopt the right one".format(root, len(runs), ", ".join(sorted(runs))))
        run_id = list(runs)[0]
        m["run_id"] = run_id
        _write_manifest(root, m)
        _log(root, "record run_id={} (adopted at resolve: the only run of an undeclared-id chain)".format(run_id))

    stray = sorted(r for r in runs if r != run_id)
    if stray:
        raise Refuse("{} holds run(s) {} besides the chain's run {}: a segment started a second run (a silent "
                     "restart?). Inspect, then move the stray folder aside or list it in ignored_runs.".format(
                         root, ", ".join(stray), run_id))
    last = os.path.join(root, run_id, "last.ckpt")
    if not os.path.isfile(last):
        raise Refuse("the chain's run {} has no {}: a resume would fail or restart; refusing".format(run_id, last))
    step = checkpoint_step(last)
    action = "done" if end_step is not None and step >= end_step else "resume"
    return {"CHAIN_ACTION": action, "CHAIN_RUN_ID": run_id, "CHAIN_EXPECT_STEP": str(step), "CHAIN_LAST_CKPT": last}


def cmd_resolve(a):
    out = _resolve(a.root, a.end_step)
    _log(a.root, "resolve action={} run_id={} expect_step={} end_step={}".format(
        out["CHAIN_ACTION"], out["CHAIN_RUN_ID"] or "-", out["CHAIN_EXPECT_STEP"], a.end_step))
    if a.format == "shell":
        for k in sorted(out):
            print("{}='{}'".format(k, out[k]))
    else:
        print(json.dumps(out))
    sys.stderr.write("[chain] {}: {} run={} step={} end={}\n".format(
        a.root, out["CHAIN_ACTION"], out["CHAIN_RUN_ID"] or "(new)", out["CHAIN_EXPECT_STEP"], a.end_step))


def cmd_record(a):
    m = _read_manifest(a.root)
    ignored = set(m.get("ignored_runs", []))
    runs = sorted(r for r in runs_with_checkpoints(a.root) if r not in ignored)
    if m.get("run_id") is None:
        if len(runs) == 1:
            m["run_id"] = runs[0]
            _write_manifest(a.root, m)
            _log(a.root, "record run_id={}".format(runs[0]))
        elif not runs:
            _log(a.root, "record: no checkpoint written yet")
            print("[chain] no checkpoint written yet; the next segment starts fresh again")
            return
    run_id = m["run_id"]
    stray = [r for r in runs if r != run_id]
    if stray:
        _log(a.root, "record STRAY runs {} besides {}".format(stray, run_id))
        raise Refuse("a second run appeared in {}: {} besides {}".format(a.root, stray, run_id))
    last = os.path.join(a.root, run_id, "last.ckpt")
    step = checkpoint_step(last) if os.path.isfile(last) else None
    _log(a.root, "record run_id={} last_step={}".format(run_id, step))
    print("[chain] run {} last.ckpt step {}".format(run_id, step))


_RESOLVE_RE = re.compile(r" resolve action=(fresh|resume) run_id=\S+ expect_step=(\d+) ")


def resolved_start_steps(root):
    """Start steps of the segments that trained (fresh or resume), oldest first, from CHAIN.log."""
    path = os.path.join(root, LOG)
    if not os.path.isfile(path):
        return []
    with open(path) as fh:
        return [int(m.group(2)) for m in (_RESOLVE_RE.search(line) for line in fh) if m]


def cmd_next_check(a):
    """May this segment submit its successor? Called right after resolve, so the last start is this segment's."""
    if os.path.exists(os.path.join(a.root, STOP)):
        raise Refuse("{} exists: the chain is stopped; no successor".format(os.path.join(a.root, STOP)))
    starts = resolved_start_steps(a.root)
    if not starts:
        raise Refuse("no resolve line in {}: next-check must run after chain_resolve".format(LOG))
    same = 0
    for step in reversed(starts):
        if step != starts[-1]:
            break
        same += 1
    if same >= a.max_same_start:
        raise Refuse("{} segments in a row started at step {} (no checkpoint written by the last {}): the chain "
                     "is not progressing; no successor. Read the last segments' logs, then resubmit the job file "
                     "by hand.".format(same, starts[-1], same - 1))
    print("[chain] successor allowed ({} segment(s) in a row at step {}, limit {})".format(
        same, starts[-1], a.max_same_start))


# Segment length per cluster (decision-rate plan R2, docs epics/misc/20261130_decision_rate.md s3, 30 Nov 2026): every
# gap between segments is queue time, so a segment should be as long as the QOS allows. AG chains with 12 h segments
# lost 40 % of chain wall to gaps in Nov 2026 (33 gaps, median 10.8 h). Jupiter is capped at 12 h by the owner's rule.
# Hours: (recommended segment, hard cap or None). Leonardo 96 h needs QOS boost_qos_lprod (normal: 24 h).
SEGMENT_WALL_H = {"ag": (48, None), "ac": (48, None), "jupiter": (12, 12), "mn5": (72, None), "leonardo": (96, None)}


def cluster_key(name):
    """Map a Slurm ClusterName (or a host name) to a SEGMENT_WALL_H key, or None."""
    n = (name or "").strip().lower()
    for key, pats in (("jupiter", ("jupiter", "jpbo", "jureap")), ("leonardo", ("leonardo", "lrd")),
                      ("mn5", ("mn5", "marenostrum", "glogin", "alogin")), ("ag", ("ag",)), ("ac", ("ac",))):
        if any(n == p or n.startswith(p + "-") or n.startswith(p + "_") or (len(p) > 2 and p in n) for p in pats):
            return key
    return None


def slurm_hours(t):
    """Slurm time limit ([D-]HH:MM:SS, HH:MM:SS, MM:SS, MM, UNLIMITED) -> hours (float), None if unreadable."""
    t = (t or "").strip()
    if not t or t.upper() in ("UNLIMITED", "INFINITE", "NONE", "N/A"):
        return None
    days = 0
    if "-" in t:
        d, t = t.split("-", 1)
        days = int(d)
    parts = [int(x) for x in t.split(":")] if t else [0]
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h, (m, s) = (0, parts) if days == 0 else (parts[0], (parts[1], 0))
    else:
        h, m, s = (0, parts[0], 0) if days == 0 else (parts[0], 0, 0)
    return days * 24 + h + m / 60.0 + s / 3600.0


def sbatch_time(job_file):
    """The --time / -t of a job file's #SBATCH lines (last one wins, like sbatch), or None."""
    val = None
    with open(job_file) as fh:
        for line in fh:
            m = re.match(r"\s*#SBATCH\s+(?:--time[= ]\s*|-t\s*)(\S+)", line)
            if m:
                val = m.group(1)
    return val


def wall_verdict(cluster, time_limit, qos="", need_hours=None):
    """(level, message): level ok | warn | unknown. Never refuses: the segment trains either way.
    need_hours: compute the run still needs; a limit that covers it is ok even when shorter than the cluster allows."""
    key = cluster_key(cluster)
    hours = slurm_hours(time_limit)
    if key is None or hours is None:
        return "unknown", "segment wall not checked (cluster {!r}, time limit {!r})".format(cluster, time_limit)
    want, cap = SEGMENT_WALL_H[key]
    if key == "leonardo" and want > 24 and (qos or "").strip() and qos.strip() != "boost_qos_lprod":
        want = 24
    if cap is not None and hours > cap + 1e-6:
        return "warn", ("segment wall {:.0f} h on {} is above the {} h cap (owner rule): set #SBATCH --time="
                        "{:02d}:00:00".format(hours, key, cap, cap))
    if hours + 1e-6 < want and need_hours is not None and need_hours <= hours + 1e-6:
        return "ok", "segment wall {:.0f} h on {} covers the {:.1f} h the run still needs".format(hours, key, need_hours)
    if hours + 1e-6 < want:
        return "warn", ("segment wall {:.0f} h on {} is below the {} h the QOS allows: every segment end costs a "
                        "queue gap (AG Nov 2026: 40 % of chain wall). Set #SBATCH --time={} in the job file; if the "
                        "body caps steps per segment, raise that budget too (a longer --time alone changes "
                        "nothing).".format(hours, key, want, "{}-{:02d}:00:00".format(want // 24, want % 24)
                                           if want >= 24 else "{:02d}:00:00".format(want)))
    return "ok", "segment wall {:.0f} h on {} (recommended {} h)".format(hours, key, want)


def cmd_wall_check(a):
    cluster = a.cluster or os.environ.get("CHAIN_CLUSTER") or os.environ.get("SLURM_CLUSTER_NAME") or ""
    time_limit = a.time_limit if a.time_limit else (sbatch_time(a.job_file) if a.job_file else None)
    need = a.need_hours
    if need is None and os.environ.get("CHAIN_WALL_NEED_H"):
        need = float(os.environ["CHAIN_WALL_NEED_H"])
    level, msg = wall_verdict(cluster, time_limit, a.qos or "", need)
    print("[chain] {}{}".format("WARNING: " if level == "warn" else "", msg),
          file=sys.stderr if level == "warn" else sys.stdout)
    if level == "warn" and a.root and os.path.isdir(a.root):
        _log(a.root, "wall WARNING " + msg)
    if level == "warn" and a.strict:
        raise Refuse(msg)


def cmd_log(a):
    _log(a.root, " ".join(a.text))


def cmd_step(a):
    print(checkpoint_step(a.ckpt))


def cmd_status(a):
    m = _read_manifest(a.root)
    print(json.dumps(m, indent=2, sort_keys=True))
    if os.path.exists(os.path.join(a.root, STOP)):
        print("STOPPED: {} exists".format(os.path.join(a.root, STOP)))
    for r, has_last in sorted(runs_with_checkpoints(a.root).items()):
        step = checkpoint_step(os.path.join(a.root, r, "last.ckpt")) if has_last else None
        tag = "chain" if r == m.get("run_id") else ("ignored" if r in m.get("ignored_runs", []) else "STRAY")
        print("{:8s} {} last.ckpt step {}".format(tag, r, step))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("init", help="declare a new chain in a checkpoint root (login node)")
    s.add_argument("--root", required=True)
    s.add_argument("--note", default="")
    s.add_argument("--ignore-existing", action="store_true", help="start a new run beside runs already there")
    s = sub.add_parser("adopt", help="declare an existing run as the chain's run (live or moved chain)")
    s.add_argument("--root", required=True)
    s.add_argument("--run-id", required=True)
    s.add_argument("--note", default="")
    s = sub.add_parser("resolve", help="what this segment does (inside the job, before training)")
    s.add_argument("--root", required=True)
    s.add_argument("--end-step", type=int, default=None)
    s.add_argument("--format", choices=("shell", "json"), default="shell")
    s = sub.add_parser("record", help="record the run id and catch a second run (inside the job, after training)")
    s.add_argument("--root", required=True)
    s = sub.add_parser("next-check", help="may this segment submit its successor (inside the job, after resolve)")
    s.add_argument("--root", required=True)
    s.add_argument("--max-same-start", type=int, default=3,
                   help="stop when this many segments in a row started at the same step (default 3)")
    s = sub.add_parser("wall-check", help="is the segment wall the longest the cluster allows (warning only)")
    s.add_argument("--cluster", default=None, help="ag, ac, jupiter, mn5, leonardo (default: $CHAIN_CLUSTER, "
                   "$SLURM_CLUSTER_NAME)")
    s.add_argument("--time-limit", default=None, help="Slurm time limit, e.g. 12:00:00 or 2-00:00:00")
    s.add_argument("--job-file", default=None, help="read the limit from this file's #SBATCH --time (login node)")
    s.add_argument("--qos", default="")
    s.add_argument("--need-hours", type=float, default=None,
                   help="compute the run still needs (default $CHAIN_WALL_NEED_H); a limit covering it is ok")
    s.add_argument("--root", default=None, help="chain root: a warning is also written to CHAIN.log")
    s.add_argument("--strict", action="store_true", help="exit 3 on a warning (lint before submitting)")
    s = sub.add_parser("log", help="append a line to CHAIN.log")
    s.add_argument("--root", required=True)
    s.add_argument("text", nargs="+")
    s = sub.add_parser("step", help="print the global_step of a checkpoint")
    s.add_argument("ckpt")
    s = sub.add_parser("status", help="manifest and runs of a chain")
    s.add_argument("--root", required=True)
    a = p.parse_args(argv)
    if not a.cmd:
        p.error("a command is required")
    if getattr(a, "root", None):
        a.root = os.path.abspath(a.root)
    try:
        {"init": cmd_init, "adopt": cmd_adopt, "resolve": cmd_resolve, "record": cmd_record,
         "next-check": cmd_next_check, "wall-check": cmd_wall_check, "log": cmd_log, "step": cmd_step, "status": cmd_status}[a.cmd](a)
    except Refuse as e:
        sys.stderr.write("[chain] REFUSED: {}\n".format(e))
        if a.cmd in ("resolve", "record", "next-check") and os.path.isdir(getattr(a, "root", "")):
            try:
                _log(a.root, "{} REFUSED: {}".format(a.cmd, e))
            except OSError:
                pass
        return REFUSE
    return 0


if __name__ == "__main__":
    sys.exit(main())
