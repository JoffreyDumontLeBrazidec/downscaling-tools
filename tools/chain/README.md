# Chain resume method (every cluster)

A training chain is one run trained by several Slurm segments (time limits). On 2026-10-09 the Atos resume
segments of weight decay 0, Muon, SOAP and the patch decoder were found starting from the donor instead of
resuming: the mode was given in front of `sbatch` (`WK_MODE=resume sbatch ...`), Atos sets
`SBATCH_EXPORT=NONE` so the variable never reached the job, and the job file fell back on its default, a warm
start from the donor. Weight decay 0 trained a donor restart for hours.

The cause is general, not Atos-only: **the segment's mode came from the submitter, and the fallback was the
destructive start.** Any lost variable, wrong default, copied job file or moved run does the same on any
cluster. This method removes the mode variable altogether.

## The method

1. **One job file for every segment.** The file carries no mode. Segments differ only by their
   `--dependency=afterany:<previous>`; the chain is the same file submitted N times.
2. **The mode is read from disk, at the segment's start.** The checkpoint root (the folder holding
   `<run_id>/last.ckpt`) carries a manifest `CHAIN.json`. `chain_state.py resolve` decides:
   - no manifest: **refuse** (exit 3). A chain is declared once, on the login node, with `init` (new chain)
     or `adopt --run-id` (existing or moved run). A typo in the root, a run copied without its manifest,
     or a forgotten init never becomes a fresh start;
   - manifest, no run yet: `fresh` (the body's own donor or fork start; expected step 0);
   - the chain's run has `last.ckpt`: `resume` that run id; expected step = the `global_step` stored in
     that `last.ckpt` (read without torch);
   - that step is at or past the end step: `done`, exit 0 without training;
   - the recorded run has no `last.ckpt`, or a second run folder with checkpoints appeared, or two runs and
     none recorded: **refuse** (exit 3) and say which.
3. **The start step is checked after the checkpoint loads.** Training is launched through
   `chain_guard_launch.py --expect-step N`, which adds a Lightning callback: at `on_train_start`, after the
   restore, `trainer.global_step` must equal N, or every rank stops before the first optimiser step. This
   catches what the resolver cannot see: a lane YAML forcing `load_weights_only` or a `warm_start` (weights
   load, the step and optimiser restart at 0), or anemoi's MLflow dry-run path, which turns
   `start_from_checkpoint` off and trains from scratch (`train.py` `_check_dry_run`). No anemoi change; works
   on any branch.
4. **After training, `record`** writes the run id into the manifest (first segment) and fails loudly if a
   second run appeared. `CHAIN.log` beside the manifest keeps one line per resolve, record and refusal.

Exit 0 on `done` lets an `afterany` chain run past its end harmlessly. Exit 3 stops a segment in seconds,
with the reason in the job's `.err`, and the next segment refuses the same way until a person fixes the state.

## Use

On the login node, once per chain (Python 3.6 is enough):

```bash
python3 chain_state.py init  --root <ckpt_root> --note "fork from donor 12dcefea, NL35, 100k"
python3 chain_state.py adopt --root <ckpt_root> --run-id <id>     # a chain already running, or a moved run
python3 chain_state.py status --root <ckpt_root>
```

In the job body, after activating the venv (copy `tools/chain/` into the sandbox's `jobs/chain/` and record the
commit, so the sandbox stays self-contained):

```bash
source "$EXP/jobs/chain/chain_segment.sh"
chain_resolve "$CKPT_ROOT" "$END_STEP"               # exits 0 if done, 3 if refused
if [[ "$CHAIN_ACTION" == fresh ]]; then
  start=("system.input.warm_start=$DONOR" "training.transfer_learning=True" "training.load_weights_only=True"
         "training.run_id=null" "training.fork_run_id=null")
else
  mapfile -t start < <(chain_resume_overrides)       # training.run_id=$CHAIN_RUN_ID, no fork, no warm start
fi
set +e
srun --kill-on-bad-exit=1 python "$CHAIN_TOOLS/chain_guard_launch.py" --expect-step "$CHAIN_EXPECT_STEP" \
     --root "$CKPT_ROOT" -- anemoi-training train "${overrides[@]}" "${start[@]}"
rc=$?
set -e
chain_record "$CKPT_ROOT"
exit $rc
```

`<entry>` after `--` may be a console script (`anemoi-training train`), a wrapper script
(`$EXP/jobs/train_with_peakmem_h9.py`), or `-m <module>`. Submit the same file N times:

```bash
j=$(sbatch --parsable job.sbatch); for i in 2 3 4; do j=$(sbatch --parsable --dependency=afterany:${j%%;*} job.sbatch); done
```

### On-demand segments (one submission per chain)

Instead of pre-submitting N segments, the job body may call `chain_next "$CKPT_ROOT"` right after `chain_resolve`.
The segment then queues the same job file once more with `--dependency=afterany:<this job>`, before it trains, so
a segment that dies in its first minutes still has its successor. The chain is submitted once
(`sbatch job.sbatch`) and runs until `done`. Idea borrowed from ecmwf/ml-conductor's requeue loop, without its
always-on supervisor (docs `epics/misc/20261011_ml_conductor_evaluation.md`).

No successor is queued when:
- the chain is `done` or refused (the segment exits before `chain_next`);
- `CHAIN.stop` exists in the checkpoint root (also makes any queued segment exit 0 at once): **to stop a chain,
  `touch <root>/CHAIN.stop`**, then `scancel` the running segment if it should not finish. A bare `scancel` of the
  running segment is not a stop: its `afterany` successor starts;
- three segments in a row started at the same step (no checkpoint written by the last two): the chain is not
  progressing and needs a person (`--max-same-start`, second argument of `chain_next`);
- a pending job already runs the same command (an older pre-submitted series, or a resubmission by hand);
- `sbatch` fails (warning in the `.err`, line in `CHAIN.log`; the current segment still trains).

Tested on the clusters on 2026-10-11 (4-job toy chain 0→3000, one `sbatch`): Atos AC (`ecsbatch` wrapper works
inside a job), AG, Leonardo, Jupiter and MN5 (`acc_ehpc`) ran the whole chain. Queue limits that
break self-submission: **MN5 `acc_debug` has MaxSubmitPU=1**, so a running job can never queue its successor (the
segment warns and the chain ends): use `acc_ehpc`. Atos `dg` allows one running job per account, shared by all our
sessions.

Each decision is a line in `CHAIN.log` (`next queued job=...`, `next already queued`, `next NOT submitted`,
`next-check REFUSED`). The job's own `SLURM_*` variables (except `SLURM_CONF`) are removed from the successor's
`sbatch`; it is submitted from `SLURM_SUBMIT_DIR`, with the job file's own `#SBATCH` lines.

Moving a run to another cluster: copy the run folder and `CHAIN.json` together (or `adopt` on arrival).
Extending a run past its planned end: raise `END_STEP` in the job file (and switch the loss per the
standing rules); the resolver then resumes instead of reporting `done`.

## Overlap mode (`chain_handover.py`, 28 Nov 2026)

Why: on MareNostrum 5 a job held by a dependency gets `AccrueTime=Unknown` and no `sprio` row (PriorityFlags
empty, age weight 100000 = as large as fair share), so an `afterany` successor starts queueing with zero age
when its predecessor ends. Our 2-node `acc` jobs waited a median 40.2 h once eligible when they had been held
(n=8), 8.9 h when submitted free (n=13), last 60 days (docs `scripts/queue_probe/`).

The successor is queued with NO dependency (optionally `--begin=now+S`) and takes the run over when it starts:

```bash
source "$EXP/jobs/chain/chain_segment.sh"
chain_takeover "$CKPT_ROOT"                     # FIRST: wait for the running writer's next checkpoint, scancel it,
                                                #  wait until Slurm no longer lists it; exit 3 if that fails
chain_resolve  "$CKPT_ROOT" "$END_STEP"
chain_next_overlap "$CKPT_ROOT" "$BEGIN_DELAY_S"   # instead of chain_next
```

One writer: `CHAIN.writer` names the job that trains; `.chain_takeover.lock` (mkdir) serialises takeovers; the
new job trains only after `squeue`/`sacct` stop listing the old one (a query error is never read as gone). The
old writer is stopped with a plain `scancel` (SIGTERM). Never `--signal=USR1`: pytorch_lightning's SLURM plugin
answers USR1 by saving an `hpc_ckpt` and REQUEUEING the job, which would bring a second writer back later. A
requeued (PENDING) writer found at takeover is cancelled. Options: `--timeout` (default 1.5 h: then
`--on-timeout kill` or `refuse`), `--stable` (90 s unchanged before the cancel), `--kill-wait` (900 s).
Cost per handover: the successor's GPUs idle until the next checkpoint plus its start-up. Set the begin delay
from the cluster's measured waits so handovers happen late in a segment, not minutes after its start.
Tests: `tests/test_handover.py` (fake Slurm). Real-Slurm smoke without GPUs: `smoke/` (CPU partitions,
`overlap_smoke_audit.py` checks that writers never interleave).

### Mode on disk, pools of chains, rollout scripts (28 Nov 2026)

- `chain_next_auto ROOT` replaces `chain_next` in a body that should serve every mode: `ROOT/CHAIN.pool` (or a pilot
  job) -> queue nothing; `ROOT/CHAIN.overlap` (first word = `--begin` delay in s) -> overlap successor; else classic
  `afterany` (chain_next). `chain_takeover` before `chain_resolve` is harmless in classic mode.
- Pilot pool (`chain_pool.py`, `pilot_job.sh`): N chains with the SAME resources share generic pilot jobs. A pilot
  that starts trains the idle chain (oldest checkpoint first), else the chain whose writer has the least time left,
  claims it (`CHAIN.claim`), queues the next pilot while fewer than (active chains) are pending, then runs that
  chain's body. Pool file: `root<TAB>end_step<TAB>body [args]`. Tests `tests/test_pool.py`; smoke
  `smoke/pool_smoke_setup.sh`.
- `rollout/`: `edit_body.py` (exact-anchor body edits, refuses on doubt), `apply_mn5_muon_overlap.sh`,
  `apply_leo_useq_pool.sh` (dry by default, `--apply` to change; they never submit or cancel).

## Input store guard (`store_guard.py`, `chain_store_guard`)

On 2026-11-09 the Atos scratch purge (each file deleted about 30 days after its last access) removed single row
chunks from the E2-v4 box stores and the E2 forcings store, and the small `count/` and `has_nans/` arrays. Zarr
returns the fill value (0.0) for a missing chunk, so a job reading those rows trains or scores on zeros without
any error. R4's job body had no check.

Call the guard in every job body that reads a zarr store from purgeable storage, before `chain_resolve`:

```bash
source "$EXP/jobs/chain/chain_segment.sh"
chain_store_guard --config "$EXP/config/run.yaml"     # every `dataset: <...>.zarr` in the config; exit 49 if not complete
```

It reads only directory listings and the `.zarray` files (no chunk, so no access time is refreshed) and checks,
for every array of every store: `.zarray` present, chunk files = the count the shape and chunks imply (dot-files
and rsync temporaries ignored). `STORE_GUARD_ALLOW_INCOMPLETE=1` downgrades the refusal to a warning, for timing
smokes only. Repair lists: `python3 store_guard.py missing <store> --ranges` prints the missing row indices of
`data`. A store written with skipped all-fill-value chunks would be reported as incomplete; anemoi-datasets
stores write every chunk.

## One writer, liveness and churn in overlap and pool mode (review of 28 Nov 2026)

Body order: `chain_takeover` -> `chain_resolve` -> `chain_next_auto` -> `chain_fence` -> `srun ...`.

| risk | mechanism | where |
|---|---|---|
| two starters at once, or a stale lock | lock FILE taken with link(2), owner written before the name exists; a stale lock is removed under a second lock and only if it still names the dead owner | `take_lock` (also the pool lock) |
| a body without `chain_takeover` (old pre-submitted segment, hand-made job) | `chain_resolve` refuses (exit 3) while `CHAIN.writer` names another job that Slurm lists | `chain_handover.py check` |
| a writer Slurm lost sight of (cut-off node), a protocol bug | fence: the segment reads `CHAIN.writer` every 60 s and cancels and kills itself when it names another job or another restart of the same job | `chain_fence` |
| requeue after a node failure | the requeued job runs `chain_takeover` again; a writer that turns PENDING during a takeover is cancelled at once; a requeued writer waits 150 s so an old copy can fence itself | `takeover` |
| slurmctld outage | every Slurm question is retried for `CHAIN_SLURM_PATIENCE` s (default 1800) before a refusal; an error is never read as "gone" | `job_state` |
| the successor refused, was cancelled, or was never queued | keeper: the running writer checks every 15 min that a job with its command is pending or running, and queues one if not (at most 8 per segment) | `chain_fence` on a `CHAIN.overlap` chain |
| churn on a quiet queue (successor starts minutes after the writer) | yield: `CHAIN.overlap` = `<begin delay s> <min writer age s>`; a successor that finds a writer younger than the min age queues itself again with `--begin` and exits 0 | `takeover --min-writer-age` |

`--begin` delays also delay age accrual (a job with a future begin time is not eligible), so prefer begin delay 0
with a min writer age (e.g. `0 21600` on a 24 h segment). Pool chains have the fence but no keeper yet.
`smoke/shape_probe.sh` prints the scheduler's expected start per job shape (`sbatch --test-only`, nothing submitted).

## Segment length per cluster (`wall-check`, 30 Nov 2026)

Every segment end is a queue gap. In November 2026 AG chains with 12 h segments lost 40 % of chain wall to gaps
(33 gaps, median 10.8 h; docs `epics/misc/20261130_decision_rate.md` s3). Set the job file's `#SBATCH --time` to the
longest segment the QOS allows:

| Cluster (Slurm ClusterName) | QOS | Segment |
|---|---|---|
| AG (`ag`), AC (`ac`) | `ng` (MaxWall 2-00:00:00) | `--time=2-00:00:00` |
| Jupiter | booster | `--time=12:00:00` (owner cap; above it warns too) |
| MN5 | `acc_ehpc` (3 d) | `--time=3-00:00:00` |
| Leonardo | `boost_qos_lprod` (4 d) | `--time=4-00:00:00` (`normal`: 24 h) |

`chain_next` and `chain_next_overlap` call `chain_wall_check`: a shorter (or, on Jupiter, longer) limit prints a
WARNING and writes `wall WARNING ...` to `CHAIN.log`; it never stops the segment. A limit that covers what the run still needs is fine: set `CHAIN_SEC_PER_STEP=<s>` in
the job file (need = steps left x s/step) or pass `--need-hours`. Cluster from `$CHAIN_CLUSTER`, else
`$SLURM_CLUSTER_NAME` (empty on login nodes). Lint a job file before submitting:

```bash
python3 chain_state.py wall-check --cluster ag --job-file job.sbatch --strict   # exit 3 if the segment is short
```

A longer `--time` only helps when the body ends a segment at the wall (Slurm kill; `last.ckpt` every 1k steps). If a
body caps the steps per segment, raise that budget too. A queued successor keeps the limit it was submitted with
(users cannot raise a pending job's `TimeLimit`): edit the file, then cancel and resubmit the pending successor with
the same `afterany`. A job held by a dependency earns no queue age, so this costs no priority.

## Smokes on the debug QOS (`smoke_qos.py`, 30 Nov 2026)

Every smoke goes on the debug QOS of its cluster, and no chain waits (`afterok`) on a smoke in the normal QOS.
Why (GPU jobs named *smoke*, sacct 10-30 Nov): median wait on the normal QOS AG `ng` 2.1 h (n=24), MN5 `acc_ehpc`
2.6 h (n=7, max 57 h); on the debug QOS AG `dg` 0.2 h (n=36), MN5 `acc_debug` 0.0 h (n=2), Leonardo
`boost_qos_dbg` 0.0 h (n=17). On MN5 a job held by a dependency earns no queue age (Muon chain 49420556 lost 2.4
days behind its `acc_ehpc` smoke 49420555). Evidence: docs `epics/misc/20261130_decision_rate.md` s13.

```bash
mapfile -t dbg < <(python3 smoke_qos.py flags --cluster mn5 --nodes 2 --time 01:30:00)   # exit 1: does not fit
s=$(sbatch --parsable "${dbg[@]}" smoke.sbatch)
python3 smoke_qos.py sbatch-after "$s" -- chain.sbatch      # refuses if $s is pending/running on a normal QOS
python3 smoke_qos.py check-job smoke.sbatch --cluster ag    # lint a smoke file's #SBATCH lines
python3 smoke_qos.py limits                                 # the table and where each number comes from
```

Limits read with `sacctmgr show qos` on 30 Nov 2026:

| Cluster | Debug QOS | Wall | Nodes | Jobs at a time |
|---|---|---|---|---|
| AG | `dg` | 1 h | 2 | 1 running + 4 submitted per account (ecaifs, ecrdmomu) |
| AC | `dg` | 1 h | 2 | 1 running + 4 submitted per account |
| Leonardo | `boost_usr_prod` + `boost_qos_dbg` | 30 min | 8 (32 GPUs per user) | 2 running + 4 submitted per user |
| MN5 | `acc_debug` | 2 h | 8 | 1 per user, queued and running together |
| Jupiter | none known | - | - | - |

A smoke that does not fit (longer, wider, or a wave of arms on MN5 where only one debug job may be queued): cut it to
the debug wall (fewer steps; it must still cover start-up, memory, the first checkpoint write, the first validation
pass and one resume; it does not measure the rate), run several
arms one after the other inside one debug job, or submit the chain FREE (no dependency) and stop it with
`CHAIN.stop` if the smoke fails. A smoke that stays off the debug QOS passes the docs launch lint only with
`check_launch.py --kind smoke --waive S16="<reason>"`. Never self-submit chain segments from `acc_debug` (MaxSubmitPU 1, see above).

## Tests

`python -m pytest tools/chain` (112 tests, one needs pytorch_lightning; about 40 s on CPU; `tests/test_store_guard.py` covers the store guard): the resolver's decision table on synthetic
checkpoints, and an end-to-end chain through `tests/toy_job.sh` around a tiny Lightning trainer with anemoi's
start semantics: refuse without a manifest, fresh from a donor, resume with the same job file, `done`, the
guard stopping a weights-only resume, and the 2026-10-09 failure (a segment starting from the donor) stopped
before it trains or writes a second run. `tests/test_chain_next.py` runs the self-submitting job
`tests/toy_next_job.sh` under a fake Slurm (`tests/fake_slurm/`): one submission runs a whole chain, no progress
stops it after three segments, progress resets the count, `CHAIN.stop`, no duplicate of a pending segment, and no
`SLURM_*` leak into the successor's submission.

## Triton kernel guard (rule 47, 17 Nov 2026)

`kernel_guard.py` refuses the old (pre-bbca1748) Triton GraphTransformer kernel `anemoi/models/triton/gt.py`.
The test is a git-blob ALLOWLIST (`ALLOWED_GT_BLOBS`, 5 fixed blobs on 17 Nov 2026, ds-trunk = `88b036167a14`):
any other gt.py, old or hand-edited, stops the process with exit 97 before the module body runs. Not an
ImportError, because anemoi falls back to another backend on ImportError.

It is armed in four places, so no single forgotten line lets the old kernel run:

| where | when | how |
|---|---|---|
| `chain_resolve` (chain_segment.sh) | job start, before the resolve | `$KERNEL_GUARD_PY kernel_guard.py check` (default `python` = the venv's) |
| `chain_guard_launch.py` | every srun rank, before the entry point | import hook in-process + check |
| `sitecustomize.py` / `python -m eval.cli` | every eval / inference interpreter | import hook |
| every shared and run venv on the clusters | every interpreter of that venv | `python kernel_guard.py install-hook <site-packages>` writes `_ds_kernel_guard.py` + `.pth` |

A job body that does not use the chain tools adds one line after activating its venv:
`python "$TOOLS/tools/chain/kernel_guard.py" check || exit 97`.
Inventory of files: `python3 kernel_guard.py file PATH...` (FIXED / OLD / UNLISTED-FIX-MARKERS).
A new fixed variant joins the allowlist only after `classify` shows both markers and the one-hot bf16 gradient
test passes (anemoi-core `models/tests/models/test_encoder_trap.py`). Tests: `tests/test_kernel_guard.py`.

## Outages (30 Nov 2026, Jupiter cooling outage of 27 Nov)

A cluster-wide outage kills the running segment mid-write. Two tools make the restart need one command at most.

- **`chain_preflight.py`**, run by `chain_resolve` before it reads the state (set `CHAIN_PREFLIGHT=0` to skip,
  `CHAIN_MLFLOW_DIR` if the MLflow folder is not `<root>/../logs/mlflow`). It drops NUL or unparsable lines from
  the chain run's MLflow metric files (original kept in `<run>/preflight_backup_<UTC>/`; 26 Nov: a NUL line in
  `metrics/lr-AdamW` killed successor 3121944 after 30 s), and, if `last.ckpt` is not a readable zip, renames it
  `last.ckpt.broken_<UTC>` and puts the newest full training checkpoint of the run (one with `optimizer_states`)
  in its place. The step guard then checks that step. It never stops a segment and logs every change in CHAIN.log.
- **`chain_rearm.py scan|apply --search <dir> [--root <ckpt_root>] [--nice-others N]`** on the login node after the
  cluster returns. Per chain root: STOPPED, DONE, LIVE (a pending or running job runs its command), REARM (no job
  left: `apply` submits its own job file once, no dependency; `chain_next` queues the rest) or UNKNOWN. The job file
  comes from `<root>/CHAIN.cmd`, written by `chain_next` from now on, or for older chains from `sacct
  WorkDir,SubmitLine` of the last job in CHAIN.log. `--nice-others N` sets nice N on every other pending job of the
  user, so training chains take the first nodes that come back. It never cancels anything.

Running sandboxes use their own copy of the kit (`jobs/chain/`): copy the new files there to get the preflight.
A keeper inside classic afterany chains was considered and not added: it dies with the job in an outage, an afterany
successor is not lost while the job runs, and JSC asks users not to query Slurm from jobs (status page, 21 Oct).

## Read on export (`chain_reads.py`, 30 Nov 2026)

Why: reads were submitted by login-node nohup drivers (`glr_reads_submit.sh`, `abl_reads_submit.sh`, `driver_ag.sh`)
or by the next fleet check. The drivers died; FS242_200k sat unscored for a day (docs ledger 168, idea I1). Here the
training segment, which runs anyway, submits the read of a pre-registered step as soon as its export lands.

Register once per chain, on the login node: a JSON file `<root>/CHAIN.reads` (format and placeholders in the
docstring of `chain_reads.py`): `tag`, the steps (`steps` list, or `every` + `to` [+ `from`]), and the `stages`
(each a job file + args, or a `wrap` command, with its own sbatch options). Then `chain_reads.py check --root <root>`.

When the export `<root>/<run_id>/inference-ema2000-*-step_<S6>.ckpt` is at least 180 s old and opens as a zip, the
segment sbatches the stages, each `afterok` the stages in its `"after"` list (default the previous stage; `"after": []`
runs it in parallel) with `--kill-on-invalid-dep=yes`, and a record job `afterany` every stage that appends one line to `<root>/VERDICT` (the VERDICT line of
`<workdir>/verdict/verdict.json` written by `eval.cli verdict`, or `NO VERDICT` with the job ids). Each job runs in
`<root>/reads/step_<S>/` (logs in `logs/`); values reach it only as arguments (Atos drops the environment). Each step
is submitted once (marker `<root>/.chain_reads/step_<S>`, O_EXCL); a failed first sbatch is retried on the next pass;
a pass submits at most 2 steps. Only `sbatch` is called from the job, never `squeue` (JSC rule).

Body order of every mode (classic, overlap, pool):

```bash
chain_takeover    "$CKPT_ROOT"
chain_resolve     "$CKPT_ROOT" "$END_STEP"
chain_next_auto   "$CKPT_ROOT"
chain_fence       "$CKPT_ROOT"
chain_reads_start "$CKPT_ROOT"     # a pass now (exports a killed segment left), then every CHAIN_READS_EVERY s (300)
srun ...                           # training (no bare `wait` after `srun &`: use `wait <pid>`)
chain_reads_stop  "$CKPT_ROOT"     # stop the loop, a last pass
chain_record      "$CKPT_ROOT"
```

No `CHAIN.reads`: both calls do nothing. A segment killed at its time limit skips the last pass; the next segment's
first pass takes the export. `chain_reads.py status --root <root>` lists each step (waiting, submitted, recorded)
and the VERDICT lines. Tests: `tests/test_reads.py`. Real-Slurm smoke: `smoke/reads_smoke.sh` (CPU only).

## Inline read: SCREEN-TC in the training allocation (`chain_reads.py` "inline", 30 Nov 2026)

Design and review: docs `epics/misc/20261130_decision_rate.md` s10, `epics/misc/support/20261130_decision_rate/G_inline_screen_design.md`.
An `"inline"` block in CHAIN.reads (keys in the chain_reads.py docstring) runs a registered step's read on the job's own
GPUs instead of queued jobs: the background pass stops training (SIGTERM to the pid given by `chain_reads_train_pid`)
only when the export and `last.ckpt` >= S are complete zips, no `*.ckpt` in the run folder is younger than `quiet_s`,
and at least `budget_s` of wall is left (scontrol EndTime). The body loop (chain_segment.sh "Inline read") then runs
`chain_reads_inline` and relaunches training from last.ckpt. Short wall: the next segment runs the screen before its
first srun. Failure or timeout: `NO FLAG ...` line and the ordinary stages as fallback. Every line carries export_t,
pause_t, flag_t, inline_s and gpu_h. Refused (ordinary stages) on overlap and pool chains. Screen command for the
36 to 9 km lane: `kits/20261116-extremes-set/jupiter/xset_inline_screen.sh` (Jupiter only in v1); acceptance against the
standard kit: `xset_inline_accept.py`; smoke: `smoke/inline_smoke_jupiter.sh`. Tests: `tests/test_inline.py`.
`timeout_s + restart_margin_s <= budget_s` is enforced. A failed SIGTERM leaves no pause file (the step goes back to
pending), so a later real crash is never relaunched by the loop. SCOPE: the toy-trainer smoke licenses use at a chain's
FINAL export only; mid-chain use needs a second smoke with the real trainer (GPU memory freed, MLflow re-attached, step
continuity, one writer), on the owner's word, before any paper chain.
