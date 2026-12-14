#!/bin/bash
# CorrDiff Europe (E2 box) inference on MN5 for one evaluation set folder $CD/sets/$SET (in/cdin_<date>.npz of
# cd_cut_inputs.py -> out/cdout_<date>_step<LLL>.npz). One draw per input member (cd_predict.py, rule-31 seeds).
# Regression = the file the diffusion was trained on; diffusion = an EMA export of run/diff_m5.
#   full:  sbatch --export=ALL,SET=s24w1,CD_REG_CKPT=<reg .mdlus>,CD_RES_CKPT=<diff .mdlus> cd_predict_mn5.sbatch
#   smoke: sbatch --qos=acc_debug --time=00:30:00 --gres=gpu:1 --ntasks-per-node=1 \
#            --export=ALL,SET=s24w1,NPROC=1,CD_PRED_ARGS="--leads 24 --max-jobs 1",CD_REG_CKPT=...,CD_RES_CKPT=... cd_predict_mn5.sbatch
# Files already written are skipped, so the full job after a smoke does not redo the smoke's file.
#SBATCH --job-name=cd_m5_pred
#SBATCH --account=ehpc01
#SBATCH --partition=acc
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/projects/ehpc01/ecm800825/sandbox/20261127-corrdiff-mn5/logs/%x_%j.out
set -euo pipefail
source /gpfs/projects/ehpc01/ecm800825/sandbox/20261127-corrdiff-mn5/kit/cd_env_mn5.sh
: "${SET:?}" "${CD_REG_CKPT:?}" "${CD_RES_CKPT:?}"
NPROC=${NPROC:-4}
ls -l "$CD_REG_CKPT" "$CD_RES_CKPT"
cd $CD_REPO/examples/weather/corrdiff
torchrun --standalone --nproc_per_node=$NPROC $CD_KIT/cd_predict.py --cfg $CD_CONF_DIR/config_training_e2v4m5_diffusion.yaml \
  --reg "$CD_REG_CKPT" --res "$CD_RES_CKPT" --inputs $CD/sets/$SET/in --out $CD/sets/$SET/out ${CD_PRED_ARGS:-}
echo "CD_PRED_FILES $(ls $CD/sets/$SET/out/cdout_*.npz | wc -l)"
echo CD_PRED_DONE
