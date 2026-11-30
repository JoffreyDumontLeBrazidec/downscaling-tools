#!/bin/bash
# Extremes set XSET-1: run xset_predict_global.py for one row inside a 1-node x 4 GH200 allocation (model sharded over 4 ranks).
# Usage: bash xset_run.sh <ROW> <predict|test|smoke> <CASES "YYYYMMDD:lead,..."> [master port]
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source $HERE/xset_runs.sh "${1:?row}"
export MODE=${2:?mode} CASES=${3:?cases}
[[ $MODE == test ]] && export OUTDIR=$XOUT/test/$1
# smoke = predict on the given cases into XOUT/smoke/<ROW>, 2 members, with the sanity bounds of the predictor made fatal
if [[ $MODE == smoke ]]; then export MODE=predict OUTDIR=$XOUT/smoke/$1 XSET_HIST=$XOUT/smoke/hist MEMBERS=2 XSET_SANITY=strict; fi
source $HERE/xset_env.sh
export OMP_NUM_THREADS=8
S6=$(printf %06d "$CKPT_STEP")
# a defined row carries its two export files (xset_define_row.sh); the first rows find them by step
ema=${EMA_FILE:-$(ls $RUN_DIR/*/inference-${EMA_TAG}-anemoi-by_step-epoch_*-step_$S6.ckpt 2>/dev/null | head -1 || true)}
raw=${RAW_FILE:-$(ls $RUN_DIR/*/anemoi-by_step-epoch_*-step_$S6.ckpt 2>/dev/null | head -1 || true)}
[[ -n "$ema" && -f "$ema" ]] || { echo "FATAL no $EMA_TAG file for step $CKPT_STEP under $RUN_DIR"; exit 7; }
[[ -n "$raw" && -f "$raw" ]] || { echo "FATAL no raw by-step file for step $CKPT_STEP under $RUN_DIR"; exit 7; }
if [[ -n "${EMA_SHA256:-}" ]]; then
  [[ "$(sha256sum "$ema" | cut -d' ' -f1)" == "$EMA_SHA256" ]] || { echo "FATAL $ema changed since the row was defined (sha256)"; exit 8; }
fi
if [[ -n "${XSET_AG_FILE:-}" ]]; then
  [[ -f "$XSET_AG_FILE" && "$(sha256sum "$XSET_AG_FILE" | cut -d' ' -f1)" == "${XSET_AG_SHA256:-}" ]] || { echo "FATAL autoguidance weak file $XSET_AG_FILE missing or changed since the row was defined (sha256)"; exit 8; }
  echo "[xset] autoguidance weak=$XSET_AG_FILE w=${XSET_AG_W:-1.0} map=${XSET_AG_WMAP:-}"
fi
export EMA_FILE=$ema RAW_FILE=$raw
[[ "$OUTDIR" == "$XOUT"/* ]] || { echo "FATAL OUTDIR $OUTDIR"; exit 9; }
echo "[xset] row=$1 mode=$MODE step=$CKPT_STEP ema=$ema sha256=$(sha256sum $ema | cut -c1-16) raw=$raw cases=$CASES members=$MEMBERS outdir=$OUTDIR kit=$(git -C $XK/downscaling-tools rev-parse --short HEAD) code=$CODE_ROOT@$(git -C $CODE_ROOT rev-parse --short HEAD) $(date -u +%FT%TZ)"
# XSET_MASTER_ADDR / XSET_SRUN_OPTS (30 Nov 2026): one draw per node inside a bigger allocation (xset_inline_screen.sh)
MASTER_ADDR=${XSET_MASTER_ADDR:-$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)}; export MASTER_ADDR MASTER_PORT=${4:-29591}
mkdir -p "$OUTDIR"
cd /tmp
t0=$(date +%s); rc=0
srun ${XSET_SRUN_OPTS:-} --kill-on-bad-exit=1 --label bash -c 'export CUDA_VISIBLE_DEVICES=0,1,2,3; exec python '"$XKIT"'/xset_predict_global.py' || rc=$?
echo "[xset] rc=$rc seconds=$(( $(date +%s) - t0 )) $(date -u +%FT%TZ)"
exit $rc
