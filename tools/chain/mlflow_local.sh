#!/bin/bash
# Node-local MLflow offline store for multi-node training jobs (7 Dec 2026, thread "Fix the MN5 job start failures";
# evidence: docs epics/misc/support/20261207_mn5_start_failures/).
#
# Why: at fit start rank 0 writes the MLflow offline store (one file per param: 1057-1661 files, plus tags and one
# file per metric) while ranks 1-7 wait in a collective with a 30-min timeout (Lightning resume_end barrier or the
# first allreduce). On some MareNostrum 5 nodes GPFS file creation drops to one file every 30-130 s (appends to open
# files stay fast); then the collective times out. 5 jobs died this way 3-6 Dec 2026 (muon_chain 49420556, 49650966,
# useq_U3 49628778, useq_U4L 49628780, w1box E-PL-F 49532249); controls on good nodes wrote the same files in 2-4 s.
# With the store on node-local /tmp no GPFS file creation sits on the collective's critical path.
#
# How: source this file from the batch script (bash, set -u safe), then
#   mlflow_local_begin "$OUTPUT/logs/mlflow"   # sets MLFLOW_LOCAL, seeds it on every node, starts the copy-back loop
#   ov+=( "diagnostics.log.mlflow.save_dir=$MLFLOW_LOCAL" )
#   srun ... training ...
#   mlflow_local_end                           # bounded final copy-back; a one-file tar if it did not finish
# Put mlflow_local_end in the EXIT trap as well (it is idempotent). A job that runs several sruns which resume a run
# created in the same job (in-job segments) calls mlflow_local_reseed before each of them.
#
# The GPFS store stays the store that readers use. Copy-back runs in the background every MLFLOW_LOCAL_SYNC_S (300 s)
# with cp -a -u (only new or newer files), so a slow node delays the copy, never training. If the final copy does not
# finish within MLFLOW_LOCAL_FINAL_S (600 s), the whole local store goes into <store>_tars/<jobid>.tar (one file);
# the next job's seed extracts the newest tar, and its copy-back loop then completes the GPFS store.
# To read a run from such a tar now: tar -xf <store>_tars/<jobid>.tar -C <store>   (on a login node).
#
# Seeding: a resumed run (training.run_id with on_resume_create_child) makes EVERY rank call get_run(parent) on the
# store, so every node gets a copy (one srun task per node) before training. If seeding fails, or rank 0 would not
# run on the batch host, the job keeps the GPFS store (old behaviour) and says so.
# MLFLOW_LOCAL_OFF=1: old behaviour (MLFLOW_LOCAL = the GPFS store, nothing else happens).

_mll_self="${BASH_SOURCE[0]}"

_mll_log() { echo "[mlflow-local] $(date -u +%FT%TZ) $*"; }

# One node: newest tar (if any) then the GPFS store, into the local dir. Used by the seed step.
_mll_seed_node() {
  local g="$1" l="$2" t
  mkdir -p "$l" || return 1
  t="$(ls -1 "${g%/}_tars"/*.tar 2>/dev/null | sort -V | tail -1 || true)"
  if [[ -n "$t" ]]; then tar -xf "$t" -C "$l" || return 1; fi
  if [[ -d "$g" ]]; then timeout "${MLFLOW_LOCAL_SEED_S:-900}" cp -a -u "$g/." "$l/" || return 1; fi
  return 0
}

mlflow_local_begin() {
  local g="${1:?mlflow_local_begin needs the GPFS store dir}" first host nn rc
  g="${g%/}"
  MLFLOW_LOCAL_GPFS="$g"
  MLFLOW_LOCAL_SYNC_PID=""
  MLFLOW_LOCAL_DONE=0
  mkdir -p "$g"
  if [[ "${MLFLOW_LOCAL_OFF:-0}" == 1 ]]; then
    MLFLOW_LOCAL="$g"; MLFLOW_LOCAL_ACTIVE=0; export MLFLOW_LOCAL
    _mll_log "OFF: store stays on $g"; return 0
  fi
  MLFLOW_LOCAL="${MLFLOW_LOCAL_ROOT:-/tmp/${USER:-u}}/mlflow_${SLURM_JOB_ID:-local}"
  host="$(hostname -s)"
  first="$(scontrol show hostnames "${SLURM_JOB_NODELIST:-$host}" 2>/dev/null | head -1 || true)"
  first="${first:-$host}"
  if [[ "$first" != "$host" ]]; then
    MLFLOW_LOCAL="$g"; MLFLOW_LOCAL_ACTIVE=0; export MLFLOW_LOCAL
    _mll_log "WARNING: batch host $host is not the first node $first (rank 0's); store stays on $g"; return 0
  fi
  nn="${SLURM_NNODES:-1}"
  if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v srun >/dev/null 2>&1; then
    timeout "${MLFLOW_LOCAL_SEED_S:-900}" srun --nodes="$nn" --ntasks="$nn" --ntasks-per-node=1 --kill-on-bad-exit=0 \
      bash "$_mll_self" __seed "$g" "$MLFLOW_LOCAL" && rc=0 || rc=$?   # the callers run under set -e
  else
    bash "$_mll_self" __seed "$g" "$MLFLOW_LOCAL" && rc=0 || rc=$?
  fi
  if [[ "$rc" != 0 ]]; then
    MLFLOW_LOCAL="$g"; MLFLOW_LOCAL_ACTIVE=0; export MLFLOW_LOCAL
    _mll_log "WARNING: seeding the node-local store failed (rc $rc); store stays on $g"; return 0
  fi
  MLFLOW_LOCAL_ACTIVE=1
  export MLFLOW_LOCAL MLFLOW_LOCAL_GPFS MLFLOW_LOCAL_ACTIVE
  (
    set +e
    sp=""
    trap '[[ -n "$sp" ]] && kill "$sp" 2>/dev/null; exit 0' TERM   # do not leave the sleep behind
    while true; do
      sleep "${MLFLOW_LOCAL_SYNC_S:-300}" & sp=$!
      wait "$sp"
      timeout "$(( ${MLFLOW_LOCAL_SYNC_S:-300} - 20 > 30 ? ${MLFLOW_LOCAL_SYNC_S:-300} - 20 : 30 ))" \
        cp -a -u "$MLFLOW_LOCAL/." "$g/" 2>/dev/null || _mll_log "copy-back round did not finish (slow GPFS?); next round continues"
    done
  ) &
  MLFLOW_LOCAL_SYNC_PID=$!
  _mll_log "store on $host:$MLFLOW_LOCAL (seeded on $nn node(s) from $g); copy-back every ${MLFLOW_LOCAL_SYNC_S:-300} s"
  return 0
}

# Between two sruns of one job (in-job segments): runs created by the last srun exist only on the first node, but a
# resume makes every rank read its parent run. Copy the first node's store to every node: one tar on GPFS
# (<store>_tars/reseed/<jobid>.tar, kept), extracted by one task per node. On failure the job carries on (the next segment then fails fast on ranks
# that miss the run, instead of hanging).
mlflow_local_reseed() {
  local g="${MLFLOW_LOCAL_GPFS:-}" t nn rc
  [[ "${MLFLOW_LOCAL_ACTIVE:-0}" == 1 && -n "$g" ]] || return 0
  t="${g}_tars/reseed/${SLURM_JOB_ID:-local}.tar"   # outside the seed's *.tar glob; overwritten each segment
  nn="${SLURM_NNODES:-1}"
  mkdir -p "${g}_tars/reseed"
  tar -cf "$t.part" -C "$MLFLOW_LOCAL" . && mv -f "$t.part" "$t" && rc=0 || rc=$?
  if [[ "$rc" == 0 ]]; then
    if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v srun >/dev/null 2>&1; then
      timeout "${MLFLOW_LOCAL_SEED_S:-900}" srun --nodes="$nn" --ntasks="$nn" --ntasks-per-node=1 --kill-on-bad-exit=0 \
        tar -xf "$t" -C "$MLFLOW_LOCAL" && rc=0 || rc=$?
    else
      tar -xf "$t" -C "$MLFLOW_LOCAL" && rc=0 || rc=$?
    fi
  fi
  if [[ "$rc" == 0 ]]; then _mll_log "reseeded $nn node(s) from the first node's store"
  else _mll_log "WARNING: reseed failed (rc $rc)"; fi
  return 0
}

mlflow_local_end() {
  local g="${MLFLOW_LOCAL_GPFS:-}" tars jid
  [[ "${MLFLOW_LOCAL_DONE:-1}" == 0 ]] || return 0
  MLFLOW_LOCAL_DONE=1
  [[ "${MLFLOW_LOCAL_ACTIVE:-0}" == 1 && -n "$g" ]] || return 0
  if [[ -n "${MLFLOW_LOCAL_SYNC_PID:-}" ]]; then kill "$MLFLOW_LOCAL_SYNC_PID" 2>/dev/null || true; wait "$MLFLOW_LOCAL_SYNC_PID" 2>/dev/null || true; fi
  if timeout "${MLFLOW_LOCAL_FINAL_S:-600}" cp -a -u "$MLFLOW_LOCAL/." "$g/"; then
    _mll_log "final copy-back to $g done"
  else
    jid="${SLURM_JOB_ID:-local}"; tars="${g}_tars"
    mkdir -p "$tars" && tar -cf "$tars/$jid.tar.part" -C "$MLFLOW_LOCAL" . && mv -f "$tars/$jid.tar.part" "$tars/$jid.tar" \
      && _mll_log "final copy-back did not finish in ${MLFLOW_LOCAL_FINAL_S:-600} s; full store in $tars/$jid.tar (tar -xf it into $g)" \
      || _mll_log "WARNING: final copy-back AND tar failed; local store left on $(hostname -s):$MLFLOW_LOCAL"
  fi
  return 0
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  case "${1:-}" in
    __seed) _mll_seed_node "$2" "$3"; exit $? ;;
    *) echo "source this file; see its header" >&2; exit 2 ;;
  esac
fi
