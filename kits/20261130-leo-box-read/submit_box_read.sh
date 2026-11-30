#!/bin/bash
# One-line submit of the 1-GPU E2 box read: submit_box_read.sh <base ckpt> <run_label> [array --time, default 03:00:00]
# The base ckpt needs inference-ema2000-<its name> beside it. Writes the raw sbatch lines to state/submitted.txt.
set -euo pipefail
L=/leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu
CKPT=$1; RUN_LABEL=$2; TIME=${3:-03:00:00}
[[ -f $CKPT && -f $(dirname $CKPT)/inference-ema2000-$(basename $CKPT) ]] || { echo "FATAL ckpt or its ema2000 export missing: $CKPT"; exit 1; }
[[ -e $L/out/$RUN_LABEL ]] && { echo "FATAL $L/out/$RUN_LABEL exists: pick a new run_label"; exit 1; }
mkdir -p $L/state $L/logs
a=$(sbatch --parsable --time=$TIME --export=ALL,CKPT=$CKPT,RUN_LABEL=$RUN_LABEL $L/kit/array.sbatch)
e=$(sbatch --parsable --dependency=afterany:$a --export=ALL,RUN_LABEL=$RUN_LABEL $L/kit/evaluate.sbatch)
echo "$(date -u +%FT%TZ) array=$a evaluate=$e run_label=$RUN_LABEL ckpt=$CKPT time=$TIME" | tee -a $L/state/submitted.txt
