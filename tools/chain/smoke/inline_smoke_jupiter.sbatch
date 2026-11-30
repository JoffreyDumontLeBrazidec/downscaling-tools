#!/bin/bash
# Inline SCREEN-TC smoke job (see inline_smoke_jupiter.sh). Args: <chain root> <downscaling-tools checkout>
#SBATCH --job-name=inline_smoke
#SBATCH --account=gkpdm
#SBATCH --partition=booster
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=02:15:00
set -eo pipefail
R=${1:?root} T=${2:?checkout}
module load Stages/2025 GCCcore/.13.3.0 Python/3.12.3 >/dev/null 2>&1 || true
export CHAIN_PY=python3 KERNEL_GUARD_PY=python3 TOY_CHAIN_TOOLS=$T/tools/chain CHAIN_READS_EVERY=30
# toy trainer: from 449,500 to 450,500, 1 s per step; last.ckpt every 100 steps (450,000 included), then resumes
export TOY_STEP_S=1 TOY_EXPORT_EVERY=100 TOY_EXPORT_AGE=0 TOY_SEG_END=450500
python3 $T/tools/chain/chain_state.py log --root $R "inline smoke job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST"
exec bash $T/tools/chain/tests/toy_inline_job.sh $R 450500
