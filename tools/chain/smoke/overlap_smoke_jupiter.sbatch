#!/bin/bash
# Overlap-mode handover proof on Jupiter booster (thread "Cut the gaps between Jupiter chain segments", 30 Nov 2026).
# Throw-away chain, 2 nodes x 4 GH200, fake trainer (no torch, GPUs unused): +100 steps every SMOKE_PERIOD s to END.
# Each segment queues its successor with NO dependency (CHAIN.overlap "0 <min writer age>"), so the successor earns
# age while the writer runs. A side loop logs the queue (priority, sprio AGE) of every pending job of this chain
# every 120 s to root/queue_probe.log, which shows whether age rises while the writer runs.
# Setup and run: see overlap_smoke_jupiter_setup.sh. Audit: python3 overlap_smoke_audit.py root 4000
#SBATCH --job-name=ovl_jup
#SBATCH --account=e-sta-destine
#SBATCH --partition=booster
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
ROOT="$SLURM_SUBMIT_DIR/root"
(
  while true; do
    ts=$(date -u +%FT%TZ)
    squeue -h -n "$SLURM_JOB_NAME" -u "$USER" -o '%i %T %V %S %Q' 2>/dev/null | sed "s/^/$ts me=$SLURM_JOB_ID q /"
    for j in $(squeue -h -n "$SLURM_JOB_NAME" -u "$USER" -t PD -o %i 2>/dev/null); do
      sprio -h -j "$j" -o '%i %Y %A %P %Q %J' 2>/dev/null | sed "s/^/$ts me=$SLURM_JOB_ID sprio(id prio age part qos size) /"
      scontrol show job "$j" 2>/dev/null | grep -oE '(EligibleTime|AccrueTime|BeginTime)=[^ ]+' | tr '\n' ' ' | sed "s/^/$ts me=$SLURM_JOB_ID $j /"; echo
    done
    sleep 120
  done
) >> "$ROOT/queue_probe.log" 2>&1 &
PROBE=$!
trap 'kill $PROBE 2>/dev/null' EXIT
export SMOKE_PERIOD="${SMOKE_PERIOD:-60}"
bash "$SLURM_SUBMIT_DIR/overlap_smoke_body.sh" "$ROOT" 4000
