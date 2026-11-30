#!/usr/bin/env python3
"""Read on export: the training chain submits its own reads, scoring and verdict (30 Nov 2026, docs ledger 168, I1).

Why: reads were submitted by login-node drivers (nohup loops such as glr_reads_submit.sh, abl_reads_submit.sh,
driver_ag.sh) or by the next fleet check. The drivers died with the login session; FS242_200k sat unscored for a
day (docs epics/misc/20261121_information_gain_audit.md s2). Here the training segment itself, which is running
anyway, notices an export at a pre-registered step and queues the read jobs with Slurm dependencies. No login
node, no Mac, no polling of Slurm (only `sbatch`; JSC asks users not to query Slurm from jobs).

Registration, once per chain, on the login node: a JSON file `<root>/CHAIN.reads` (root = the chain's checkpoint
root, the folder of CHAIN.json). Example:

    {
      "tag": "FS242",
      "every": 25000, "from": 225000, "to": 400000,        # or "steps": [200000, 250000]
      "export": "inference-ema2000-*-step_{step06}.ckpt",  # glob in <root>/<run_id>/ (this is the default)
      "workdir": "{root}/reads/step_{step}",               # default; created; each job runs there
      "stages": [
        {"name": "read",  "job": "/abs/path/read.sbatch",  "args": ["{export}", "{step}", "{workdir}"]},
        {"name": "score", "job": "/abs/path/score.sbatch", "args": ["{workdir}"], "sbatch": ["--time=02:00:00"]},
        {"name": "verdict", "wrap": "cd /abs/downscaling-tools && python -m eval.cli verdict --out {workdir}/verdict --row {tag}_{step}",
         "sbatch": ["--partition=par", "--time=00:30:00"]}
      ],
      "verdict_json": "{workdir}/verdict/verdict.json",    # default; written by `eval.cli verdict` (merge)
      "record_sbatch": ["--partition=par", "--time=00:05:00"]   # default: the last stage's sbatch options
    }

A stage is a job file ("job" + "args") or a shell command ("wrap", sbatch --wrap). A stage runs
`--dependency=afterok:<...> --kill-on-invalid-dep=yes` on the stages named in its "after" list (default: the previous
stage; "after": [] = no dependency, so independent reads run in parallel), so a failed stage cancels what depends on it
instead of leaving it pending for ever. A last, tiny "record" job (`afterany` on every stage, `--kill-on-invalid-dep=no`)
appends one line to `<root>/VERDICT`: the VERDICT line of verdict.json, or `NO VERDICT` with the job ids when a
stage failed. Values reach the jobs only as arguments (Atos drops the submitter's environment, SBATCH_EXPORT=NONE).

Placeholders: {root} {run_id} {step} {step06} {export} {export_dir} {workdir} {tag} {chain_tools} {python}.

In the job body (chain_segment.sh), after chain_resolve:

    chain_reads_start "$CKPT_ROOT"     # one pass now (exports a killed segment left), then a pass every 5 min
    srun ...                           # training
    chain_reads_stop "$CKPT_ROOT"      # stop the loop, one last pass

An export is taken when its file is at least `min_age_s` old (default 180) and opens as a zip (anemoi's
inference-*.ckpt is not written atomically). Each step is submitted once: marker `<root>/.chain_reads/step_<S>`,
created with O_EXCL. A pass submits at most `max_per_pass` steps (default 2) so a late registration does not flood
the queue. Commands:

    chain_reads.py check  --root R            # validate CHAIN.reads, list steps and their state (login node)
    chain_reads.py scan   --root R [--dry]    # one pass (what the segment runs)
    chain_reads.py record --root R --step S --jobs read=1,score=2   # run by the record job
    chain_reads.py status --root R

INLINE READ (30 Nov 2026, docs epics/misc/20261130_decision_rate.md s10, design
support/20261130_decision_rate/G_inline_screen_design.md): a registered step can instead run INSIDE the training
allocation (SCREEN-TC on the training job's own GPUs, no read queue). Add to CHAIN.reads:

    "inline": {"steps": [500000],                        # default: every planned step
               "cmd": ["/abs/xset_inline_screen.sh", "{export}", "{step}", "{workdir}", "{tag}"],
               "budget_s": 5400,                          # pause only with at least this much wall left
               "timeout_s": 4200,                         # hard limit of cmd (then fallback)
               "restart_margin_s": 900,                   # timeout_s + restart_margin_s <= budget_s (enforced)
               "quiet_s": 180,                            # no *.ckpt in the run folder younger than this
               "flag_file": "{workdir}/inline/FLAG",      # first line = the SCREEN FLAG line written by cmd
               "gpus": 32}                                # GPUs of the allocation, for the GH200-h line

When the export of an inline step is ready AND last.ckpt is at a step >= S AND nothing in the run folder is being
written AND the job has >= budget_s left (scontrol EndTime), the background pass writes a pause file and sends
SIGTERM to the training srun (pid given by chain_reads_train_pid). The body then calls chain_reads_inline, which
runs cmd, writes `SCREEN FLAG ...` (or `NO FLAG ...` + submits the ordinary stages as fallback) to <root>/VERDICT,
and the body relaunches training from last.ckpt. Too little wall: the step stays pending and the next segment runs
it first (chain_reads_inline before its first srun). Refused in v1 (ordinary stages instead): overlap and pool
chains (CHAIN.writer, CHAIN.overlap, CHAIN.pool), and any pass outside a Slurm job.

Python 3.6 compatible, stdlib only.
"""
import argparse
import glob
import signal
import json
import os
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chain_state as cs  # noqa: E402

REG = "CHAIN.reads"
VERDICT = "VERDICT"
MARKS = ".chain_reads"
KEYS = ("root", "run_id", "step", "step06", "export", "export_dir", "workdir", "tag", "chain_tools", "python")
DEFAULTS = {
    "export": "inference-ema2000-*-step_{step06}.ckpt",
    "workdir": "{root}/reads/step_{step}",
    "verdict_json": "{workdir}/verdict/verdict.json",
    "min_age_s": 180,
    "max_per_pass": 2,
    "sbatch_retries": 3,
    "sbatch_retry_wait_s": 30,
    "stale_claim_s": 3600,
}
INLINE_DEFAULTS = {"budget_s": 5400, "timeout_s": 4200, "restart_margin_s": 900, "quiet_s": 180,
                   "flag_file": "{workdir}/inline/FLAG", "gpus": 0}
INLINE_STATES = ("inline_pending", "inline_paused")


class Bad(Exception):
    pass


def _log(root, line):
    try:
        cs._log(root, "reads: " + line)
    except OSError:
        pass
    print("[chain-reads] " + line)


def load(root):
    path = os.path.join(root, REG)
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        try:
            reg = json.load(fh)
        except ValueError as e:
            raise Bad("{} is not valid JSON: {}".format(path, e))
    out = dict(DEFAULTS)
    out.update(reg)
    _validate(out, path)
    return out


def _fmt_check(text, where):
    import string
    for _, field, _, _ in string.Formatter().parse(text):
        if field is not None and field not in KEYS:
            raise Bad("{}: unknown placeholder {{{}}} (known: {})".format(where, field, " ".join(KEYS)))


def _validate(reg, path):
    if not reg.get("tag") or not isinstance(reg["tag"], str):
        raise Bad("{}: 'tag' (a short run label) is required".format(path))
    if "steps" in reg:
        if not isinstance(reg["steps"], list) or not all(isinstance(s, int) and s > 0 for s in reg["steps"]):
            raise Bad("{}: 'steps' must be a list of positive integers".format(path))
    elif "every" in reg:
        if not isinstance(reg["every"], int) or reg["every"] <= 0:
            raise Bad("{}: 'every' must be a positive integer".format(path))
        if "to" not in reg:
            raise Bad("{}: 'every' needs 'to' (the last step to read)".format(path))
    else:
        raise Bad("{}: give 'steps' or 'every'+'to'".format(path))
    st = reg.get("stages")
    if not isinstance(st, list) or not st:
        raise Bad("{}: 'stages' must be a non-empty list".format(path))
    names = set()
    for i, s in enumerate(st):
        w = "{} stage {}".format(path, i)
        if not isinstance(s, dict) or not s.get("name"):
            raise Bad("{}: each stage needs a 'name'".format(w))
        if s["name"] in names or s["name"] == "record":
            raise Bad("{}: stage name '{}' repeated or reserved".format(w, s["name"]))
        if "after" in s and (not isinstance(s["after"], list) or any(n not in names for n in s["after"])):
            raise Bad("{}: 'after' must list names of EARLIER stages (got {})".format(w, s["after"]))
        names.add(s["name"])
        if ("job" in s) == ("wrap" in s):
            raise Bad("{}: give exactly one of 'job' (job file) or 'wrap' (shell command)".format(w))
        if "job" in s:
            if not os.path.isabs(s["job"]) or not os.path.isfile(s["job"]):
                raise Bad("{}: job file {} must be an absolute path to an existing file".format(w, s["job"]))
            for a in s.get("args", []):
                _fmt_check(str(a), w)
        else:
            _fmt_check(s["wrap"], w)
        for o in s.get("sbatch", []):
            if o.startswith("--dependency") or o.startswith("-d"):
                raise Bad("{}: do not set --dependency, the hook chains the stages".format(w))
            _fmt_check(o, w)
    for k in ("export", "workdir", "verdict_json"):
        _fmt_check(reg[k], "{} '{}'".format(path, k))
    il = reg.get("inline")
    if il is not None:
        if not isinstance(il, dict):
            raise Bad("{}: 'inline' must be an object".format(path))
        for k, v in INLINE_DEFAULTS.items():
            il.setdefault(k, v)
        cmd = il.get("cmd")
        if not isinstance(cmd, list) or not cmd or not os.path.isabs(str(cmd[0])) or not os.path.isfile(str(cmd[0])):
            raise Bad("{}: inline 'cmd' must be a list whose first word is an existing absolute file".format(path))
        for a in cmd:
            _fmt_check(str(a), path + " inline cmd")
        _fmt_check(il["flag_file"], path + " inline flag_file")
        if "steps" in il and (not isinstance(il["steps"], list) or
                              any(s not in planned_steps(reg) for s in il["steps"])):
            raise Bad("{}: inline 'steps' must be planned steps".format(path))
        for k in ("budget_s", "timeout_s", "restart_margin_s", "quiet_s", "gpus"):
            if not isinstance(il[k], int) or il[k] < 0:
                raise Bad("{}: inline '{}' must be a non-negative integer".format(path, k))
        if il["timeout_s"] + il["restart_margin_s"] > il["budget_s"]:
            raise Bad("{}: inline timeout_s {} + restart_margin_s {} > budget_s {}: a screen could still run when the "
                      "wall arrives".format(path, il["timeout_s"], il["restart_margin_s"], il["budget_s"]))


def planned_steps(reg):
    if "steps" in reg:
        return sorted(set(reg["steps"]))
    return list(range(reg.get("from") or reg["every"], reg["to"] + 1, reg["every"]))


def _run_id(root):
    try:
        m = cs._read_manifest(root)
    except cs.Refuse:
        return None
    return m.get("run_id")


def _values(root, reg, step, export):
    v = {"root": root, "run_id": _run_id(root) or "", "step": str(step), "step06": "{:06d}".format(step),
         "export": export or "", "export_dir": os.path.dirname(export) if export else "", "tag": reg["tag"],
         "chain_tools": HERE, "python": sys.executable}
    v["workdir"] = reg["workdir"].format(**v)
    return v


def find_export(root, reg, step):
    """The export file of `step` in the chain's run folder (any run folder before the first record)."""
    rid = _run_id(root)
    pat = reg["export"].format(**dict(_values(root, reg, step, None), workdir=""))
    dirs = [os.path.join(root, rid)] if rid else sorted(d for d in glob.glob(os.path.join(root, "*"))
                                                        if os.path.isdir(d) and not os.path.basename(d).startswith("."))
    hits = []
    for d in dirs:
        hits += glob.glob(os.path.join(d, pat))
    return sorted(hits)[0] if hits else None


def export_ready(path, min_age):
    """Old enough and a complete zip (the central directory is at the end of the file: a partial file fails)."""
    try:
        if time.time() - os.stat(path).st_mtime < min_age:
            return False, "younger than {} s".format(min_age)
        with zipfile.ZipFile(path) as zf:
            zf.namelist()
        return True, ""
    except (OSError, zipfile.BadZipFile) as e:
        return False, "not a complete zip ({})".format(e.__class__.__name__)


def _mark(root, step):
    return os.path.join(root, MARKS, "step_{}".format(step))


def _read_mark(root, step):
    try:
        with open(_mark(root, step)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_mark(root, step, d):
    p = _mark(root, step)
    tmp = p + ".tmp.{}".format(os.getpid())
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=1, sort_keys=True)
    os.replace(tmp, p)


def _claim(root, step, export):
    """Create the step's marker with O_EXCL; False if it exists (another pass or job has it)."""
    os.makedirs(os.path.join(root, MARKS), exist_ok=True)
    p = _mark(root, step)
    d = {"state": "claimed", "job": os.environ.get("SLURM_JOB_ID", "local"), "host": os.uname()[1].split(".")[0],
         "time": cs._now(), "t": time.time(), "export": export}
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as fh:
        json.dump(d, fh, indent=1, sort_keys=True)
    return True


def _clean_env():
    """The segment's own SLURM_* variables must not leak into the read jobs (SLURM_CONF is kept)."""
    return {k: v for k, v in os.environ.items() if not (k.startswith("SLURM_") and k != "SLURM_CONF")}


def _sbatch(argv, cwd, reg):
    last = ""
    for i in range(max(1, reg["sbatch_retries"])):
        try:
            r = subprocess.run(["sbatch", "--parsable"] + argv, cwd=cwd, env=_clean_env(),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=300)
            jid = r.stdout.strip().split(";")[0]
            if r.returncode == 0 and jid.isdigit():
                return jid, ""
            last = (r.stderr or r.stdout).strip().replace("\n", " | ")[:300]
        except (OSError, subprocess.TimeoutExpired) as e:
            last = str(e)
        if i + 1 < reg["sbatch_retries"]:
            time.sleep(reg["sbatch_retry_wait_s"])
    return None, last or "sbatch failed"


def _stage_argv(s, v, dep, log_dir, name):
    opts = [o.format(**v) for o in s.get("sbatch", [])]
    if not any(o.startswith("--job-name") or o == "-J" for o in opts):
        opts.append("--job-name={}_{}_{}".format(v["tag"], name, v["step"]))
    if not any(o.startswith("--output") or o == "-o" for o in opts):
        opts.append("--output={}/%x-%j.out".format(log_dir))
    if dep:
        opts += ["--dependency={}".format(dep[0]), "--kill-on-invalid-dep={}".format(dep[1])]
    if "job" in s:
        return opts + [s["job"]] + [str(a).format(**v) for a in s.get("args", [])]
    return opts + ["--wrap={}".format(s["wrap"].format(**v))]


def _deps(reg, k):
    """Names of the stages stage k waits for (afterok): its "after" list, else the previous stage."""
    s = reg["stages"][k]
    if "after" in s:
        return list(s["after"])
    return [reg["stages"][k - 1]["name"]] if k > 0 else []


def submit_step(root, reg, step, export, dry=False):
    """Submit the stages of one step (each afterok its "after" stages, default the previous one), then the record
    job afterany all stages. Returns the marker dict."""
    v = _values(root, reg, step, export)
    log_dir = os.path.join(v["workdir"], "logs")
    if dry:
        for k, s in enumerate(reg["stages"]):
            d = _deps(reg, k)
            _log(root, "DRY step {} stage {}: sbatch {}".format(step, s["name"], " ".join(
                _stage_argv(s, v, ("afterok:" + ":".join("<{}>".format(n) for n in d), "yes") if d else None,
                            log_dir, s["name"]))))
        return {"state": "dry"}
    os.makedirs(log_dir, exist_ok=True)
    jobs, ids = [], {}
    for k, s in enumerate(reg["stages"]):
        d = _deps(reg, k)
        argv = _stage_argv(s, v, ("afterok:" + ":".join(ids[n] for n in d), "yes") if d else None, log_dir,
                           s["name"])
        jid, err = _sbatch(argv, v["workdir"], reg)
        if jid is None:
            d = {"state": "failed" if k == 0 else "partial", "jobs": jobs, "failed_stage": s["name"], "error": err,
                 "export": export, "time": cs._now()}
            _log(root, "step {} stage {} NOT submitted ({}); {}".format(
                step, s["name"], err, "will retry next pass" if k == 0 else
                "earlier stages {} are queued, the rest is NOT: needs a person".format(jobs)))
            if k > 0:
                _append_verdict(root, reg, step, "NO VERDICT: submission stopped at stage {} ({}); queued {}".format(
                    s["name"], err, ",".join("{}={}".format(n, j) for n, j in jobs)))
            return d
        jobs.append((s["name"], jid))
        ids[s["name"]] = jid
    prev = ":".join(j for _, j in jobs)
    rec_opts = list(reg.get("record_sbatch") or [o for o in reg["stages"][-1].get("sbatch", [])
                                                 if not o.startswith("--time")] + ["--time=00:10:00"])
    rec = {"name": "record", "sbatch": rec_opts,
           "wrap": "{} {} record --root {} --step {} --jobs {}".format(
               sys.executable, os.path.join(HERE, "chain_reads.py"), _q(root), step,
               ",".join("{}={}".format(n, j) for n, j in jobs))}
    argv = _stage_argv(rec, v, ("afterany:{}".format(prev), "no"), log_dir, "record")
    rjid, err = _sbatch(argv, v["workdir"], reg)
    if rjid:
        jobs.append(("record", rjid))
    else:
        _log(root, "step {} record job NOT submitted ({}); stages are queued, VERDICT line will be missing".format(
            step, err))
    _log(root, "step {} submitted {} (export {})".format(step, " ".join("{}={}".format(n, j) for n, j in jobs),
                                                         export))
    return {"state": "submitted", "jobs": jobs, "export": export, "time": cs._now(),
            "job": os.environ.get("SLURM_JOB_ID", "local")}


def _q(s):
    return "'" + s.replace("'", "'\\''") + "'"


def scan(root, dry=False, quiet=False):
    """One pass. Returns the list of steps submitted (or that would be, with dry)."""
    root = os.path.abspath(root)
    reg = load(root)
    if reg is None:
        return []
    if os.path.exists(os.path.join(root, cs.STOP)) and not reg.get("read_after_stop", True):
        return []
    done = []
    inl = set(inline_steps(reg)) if not dry else set()
    refuse = inline_refusal(root) if inl else ""
    if inl and refuse and _job() and not quiet:
        _log(root, "inline steps {} use the ordinary stages: {}".format(sorted(inl), refuse))
    for step in planned_steps(reg):
        if step in inl and not refuse:
            _inline_pass(root, reg, step, _read_mark(root, step), quiet)
            continue
        if step in inl and not _job():
            continue  # a login-node pass never submits an inline step
        if len(done) >= reg["max_per_pass"]:
            if not quiet:
                _log(root, "max_per_pass={} reached; later steps wait for the next pass".format(reg["max_per_pass"]))
            break
        m = _read_mark(root, step)
        if m is not None:
            if m.get("state") == "claimed" and time.time() - m.get("t", 0) > reg["stale_claim_s"]:
                if not m.get("stale_logged"):
                    _log(root, "step {} claim by job {} is {} s old with no result: the submitter died mid-way; "
                               "check its jobs, then delete {} to retry".format(
                                   step, m.get("job"), int(time.time() - m.get("t", 0)), _mark(root, step)))
                    m["stale_logged"] = True
                    _write_mark(root, step, m)
            continue
        export = find_export(root, reg, step)
        if not export:
            continue
        ok, why = export_ready(export, reg["min_age_s"])
        if not ok:
            if not quiet:
                print("[chain-reads] step {} export {} not ready: {}".format(step, export, why))
            continue
        if dry:
            submit_step(root, reg, step, export, dry=True)
            done.append(step)
            continue
        if not _claim(root, step, export):
            continue
        d = submit_step(root, reg, step, export)
        if d["state"] == "failed":
            os.unlink(_mark(root, step))  # nothing queued: the next pass retries
            continue
        _write_mark(root, step, d)
        done.append(step)
    return done


# ── inline read (in the training allocation) ───────────────────────────────────────────────────────────────
def _job():
    return os.environ.get("SLURM_JOB_ID") or ""


def _pause_file(root, job):
    return os.path.join(root, MARKS, "pause_{}".format(job))


def _pid_file(root, job):
    return os.path.join(root, MARKS, "train_{}.pid".format(job))


def inline_steps(reg):
    il = reg.get("inline")
    if not il:
        return []
    return sorted(set(il.get("steps") or planned_steps(reg)))


def inline_refusal(root):
    """Why inline cannot run here (v1), or '' when it can."""
    for f in ("CHAIN.writer", "CHAIN.overlap", "CHAIN.pool"):
        if os.path.exists(os.path.join(root, f)):
            return "overlap/pool chain ({} exists): inline refused in v1".format(f)
    if os.environ.get("CHAIN_POOL_PILOT") == "1":
        return "pool pilot job: inline refused in v1"
    if not _job():
        return "not inside a Slurm job"
    return ""


def wall_left(job):
    """Seconds until the job's EndTime (scontrol show job; never squeue). CHAIN_READS_END_EPOCH overrides (tests)."""
    e = os.environ.get("CHAIN_READS_END_EPOCH")
    if e:
        return float(e) - time.time()
    try:
        out = subprocess.run(["scontrol", "show", "job", str(job)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             universal_newlines=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for w in out.split():
        if w.startswith("EndTime="):
            v = w.split("=", 1)[1]
            try:
                return time.mktime(time.strptime(v, "%Y-%m-%dT%H:%M:%S")) - time.time()
            except ValueError:
                return None
    return None


def resumable_ready(root, reg, step, export=None):
    """last.ckpt at a step >= S, a complete zip, and no *.ckpt in the run folder younger than quiet_s (nothing being
    written: the kill guard). Returns (ok, why)."""
    il = reg["inline"]
    rid = _run_id(root)
    d = os.path.join(root, rid) if rid else (os.path.dirname(export) if export else None)  # fresh first segment
    if not d or not os.path.isdir(d):
        return False, "run folder not recorded yet"
    last = os.path.join(d, "last.ckpt")
    ok, why = export_ready(last, il["quiet_s"])
    if not ok:
        return False, "last.ckpt " + why
    try:
        s = cs.checkpoint_step(last)
    except Exception as e:  # noqa: BLE001  (Refuse, unpickling errors)
        return False, "last.ckpt step unreadable ({})".format(e)
    if s < step:
        return False, "last.ckpt at step {} < {}".format(s, step)
    now = time.time()
    for f in glob.glob(os.path.join(d, "*.ckpt")) + glob.glob(os.path.join(d, "*.ckpt.*")):
        try:
            if now - os.stat(f).st_mtime < il["quiet_s"]:
                return False, "{} is being written".format(os.path.basename(f))
        except OSError:
            pass
    return True, ""


def _inline_pass(root, reg, step, m, quiet):
    """Background pass for one inline step. Returns True if this step was handled (no ordinary submission)."""
    il = reg["inline"]
    job = _job()
    if m is None:
        export = find_export(root, reg, step)
        if not export or not export_ready(export, reg["min_age_s"])[0]:
            return True
        if not _claim(root, step, export):
            return True
        m = _read_mark(root, step) or {}
        m.update({"state": "inline_pending", "export_seen": cs._now(), "export_t": os.stat(export).st_mtime})
        _write_mark(root, step, m)
        _log(root, "step {} export ready: inline screen pending (job {})".format(step, job))
    if m.get("state") != "inline_pending":
        return True
    try:
        with open(_pid_file(root, job)) as fh:
            pid = int(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return True  # training not running in this job: chain_reads_inline runs it before the next srun
    ok, why = resumable_ready(root, reg, step, m.get("export"))
    if not ok:
        if not quiet:
            print("[chain-reads] step {} inline: wait ({})".format(step, why))
        return True
    left = wall_left(job)
    if left is None or left < il["budget_s"]:
        if not m.get("deferred_logged"):
            _log(root, "step {} inline DEFERRED: {} s of wall left < budget {} s; the next segment runs it first"
                 .format(step, "?" if left is None else int(left), il["budget_s"]))
            m["deferred_logged"] = True
            _write_mark(root, step, m)
        return True
    with open(_pause_file(root, job), "w") as fh:
        fh.write("{} {}\n".format(step, time.time()))
    m.update({"state": "inline_paused", "pause_t": time.time(), "pause_job": job})
    _write_mark(root, step, m)
    _log(root, "step {} inline PAUSE: SIGTERM to training pid {} ({} s of wall left)".format(step, pid, int(left)))
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as e:
        # no stale pause file: a later real crash of training must not be read as a pause and relaunched
        try:
            os.unlink(_pause_file(root, job))
        except OSError:
            pass
        m.update({"state": "inline_pending", "pause_t": None, "kill_failed": str(e)})
        _write_mark(root, step, m)
        _log(root, "step {} inline: kill {} failed ({}); pause removed, step pending again".format(step, pid, e))
    return True


def _fmt_list(argv, v):
    return [str(a).format(**v) for a in argv]


def run_inline(root):
    """Run every pending inline step in this allocation (called by the body while training is stopped).
    Returns the number of steps run (screen or fallback)."""
    root = os.path.abspath(root)
    reg = load(root)
    job = _job()
    pf = _pause_file(root, job)
    n = 0
    if reg is None or not reg.get("inline"):
        if os.path.exists(pf):
            os.unlink(pf)
        return 0
    il = reg["inline"]
    refuse = inline_refusal(root)
    for step in inline_steps(reg):
        m = _read_mark(root, step)
        if not m or m.get("state") not in INLINE_STATES:
            continue
        export = m.get("export")
        if refuse:
            _fallback(root, reg, step, m, "inline refused: " + refuse)
            n += 1
            continue
        left = wall_left(job)
        if left is None or left < il["budget_s"]:
            _log(root, "step {} inline: {} s left < budget {} s; stays pending".format(
                step, "?" if left is None else int(left), il["budget_s"]))
            continue
        v = _values(root, reg, step, export)
        flag_file = il["flag_file"].format(**v)
        os.makedirs(os.path.dirname(flag_file), exist_ok=True)
        if os.path.exists(flag_file):
            os.unlink(flag_file)
        cmd = _fmt_list(il["cmd"], v)
        m.update({"state": "inline_running", "start_t": time.time(), "run_job": job})
        _write_mark(root, step, m)
        _log(root, "step {} inline RUN: {}".format(step, " ".join(cmd)))
        t0 = time.time()
        rc, err = None, ""
        try:
            log = open(os.path.join(os.path.dirname(flag_file), "inline-{}.log".format(job or "local")), "a")
            p = subprocess.Popen(cmd, cwd=os.path.dirname(flag_file), stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            try:
                rc = p.wait(timeout=il["timeout_s"])
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                err = "timeout {} s".format(il["timeout_s"])
            log.close()
        except OSError as e:
            err = str(e)
        sec = time.time() - t0
        flag = ""
        try:
            with open(flag_file) as fh:
                flag = fh.readline().strip()
        except OSError:
            pass
        cost = "export_t={} pause_t={} flag_t={} inline_s={} gpu_h={:.1f}".format(
            _iso(m.get("export_t")), _iso(m.get("pause_t")), cs._now(), int(sec), sec * il["gpus"] / 3600.0)
        m.update({"inline_s": int(sec), "rc": rc, "end_t": time.time()})
        if rc == 0 and flag:
            _append_verdict(root, reg, step, "{} inline job={} {}".format(flag, job, cost))
            m["state"] = "inline_done"
            _write_mark(root, step, m)
        else:
            _fallback(root, reg, step, m, "inline failed (rc={} {} flag={}) {}".format(
                rc, err, "yes" if flag else "missing", cost))
        n += 1
    if os.path.exists(pf):
        os.unlink(pf)
    return n


def _iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)) if t else "-"


def _fallback(root, reg, step, m, why):
    """NO FLAG line, then the ordinary stages (separate jobs) for this step."""
    _append_verdict(root, reg, step, "NO FLAG {}; fallback to the ordinary read stages".format(why))
    d = submit_step(root, reg, step, m.get("export"))
    d.update({"inline": m, "fallback": why})
    if d["state"] == "failed":
        d["state"] = "inline_fallback_failed"
        _log(root, "step {} fallback stages NOT submitted: needs a person".format(step))
    _write_mark(root, step, d)


def was_paused(root):
    return os.path.exists(_pause_file(os.path.abspath(root), _job()))


def _append_verdict(root, reg, step, text):
    line = "{} tag={} step={} {}\n".format(cs._now(), reg["tag"] if reg else "?", step, text)
    with open(os.path.join(root, VERDICT), "a") as fh:
        fh.write(line)
    _log(root, "VERDICT step {}: {}".format(step, text))


def cmd_record(a):
    root = os.path.abspath(a.root)
    reg = load(root)
    m = _read_mark(root, a.step) or {}
    v = _values(root, reg, a.step, m.get("export"))
    vj = reg["verdict_json"].format(**v)
    line = None
    try:
        with open(vj) as fh:
            d = json.load(fh)
        line = d.get("line") or None
    except (OSError, ValueError):
        pass
    if line:
        text = "{} (file {}; jobs {})".format(line, vj, a.jobs)
    else:
        text = "NO VERDICT: {} missing after the stages ended (a stage failed or was cancelled; jobs {}; logs {}/logs)" \
            .format(vj, a.jobs, v["workdir"])
    _append_verdict(root, reg, a.step, text)
    m.update({"state": "recorded", "verdict": bool(line), "recorded": cs._now()})
    _write_mark(root, a.step, m)
    return 0


def cmd_scan(a):
    try:
        scan(a.root, dry=a.dry, quiet=a.quiet)
    except Bad as e:
        _log(os.path.abspath(a.root), "CHAIN.reads refused: {}".format(e))
        return 3
    return 0


def cmd_check(a):
    root = os.path.abspath(a.root)
    try:
        reg = load(root)
    except Bad as e:
        print("REFUSED: {}".format(e))
        return 3
    if reg is None:
        print("no {} in {}".format(REG, root))
        return 3
    print("tag {}  stages {}  run {}".format(reg["tag"], " -> ".join(s["name"] for s in reg["stages"]) + " -> record",
                                             _run_id(root) or "(not recorded yet)"))
    for step in planned_steps(reg):
        m = _read_mark(root, step)
        e = find_export(root, reg, step)
        st = m.get("state") if m else ("export ready" if e and export_ready(e, reg["min_age_s"])[0] else
                                       ("export not ready" if e else "waiting for export"))
        print("  step {:>8}  {}{}".format(step, st, "  " + " ".join("{}={}".format(n, j) for n, j in m["jobs"])
                                          if m and m.get("jobs") else ""))
    return 0


def cmd_status(a):
    rc = cmd_check(a)
    p = os.path.join(os.path.abspath(a.root), VERDICT)
    if os.path.isfile(p):
        print("VERDICT lines:")
        with open(p) as fh:
            sys.stdout.write(fh.read())
    return rc


def cmd_inline(a):
    try:
        n = run_inline(a.root)
    except Bad as e:
        _log(os.path.abspath(a.root), "CHAIN.reads refused: {}".format(e))
        return 3
    return 0 if n else 1


def cmd_paused(a):
    return 0 if was_paused(a.root) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = p.add_subparsers(dest="cmd")
    s = sp.add_parser("scan"); s.add_argument("--root", required=True); s.add_argument("--dry", action="store_true")
    s.add_argument("--quiet", action="store_true")
    s = sp.add_parser("check"); s.add_argument("--root", required=True)
    s = sp.add_parser("status"); s.add_argument("--root", required=True)
    s = sp.add_parser("record"); s.add_argument("--root", required=True); s.add_argument("--step", type=int, required=True)
    s.add_argument("--jobs", default="")
    s = sp.add_parser("inline"); s.add_argument("--root", required=True)
    s = sp.add_parser("paused"); s.add_argument("--root", required=True)
    a = p.parse_args(argv)
    if not a.cmd:
        p.print_help()
        return 2
    return {"scan": cmd_scan, "check": cmd_check, "status": cmd_status, "record": cmd_record, "inline": cmd_inline,
            "paused": cmd_paused}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
