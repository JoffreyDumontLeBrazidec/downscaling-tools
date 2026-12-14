#!/bin/bash
# CorrDiff Europe (E2 box) inference on MareNostrum 5, one evaluation set: inputs $CD/sets/$SET/in/cdin_<date>.npz
# (cd_cut_inputs.py on Atos), outputs $CD/sets/$SET/out/cdout_<date>_step<LLL>.npz (cd_rows.py on Atos). One node,
# 4 H100, one process per GPU over the (date, lead) jobs; existing outputs are skipped, so a rerun resumes.
# Weights: CD_REG_CKPT = the regression file the diffusion was trained on (EMA 2,000,000), CD_RES_CKPT = diffusion .mdlus.
# Optional CD_DATES / CD_LEADS (comma lists) restrict the jobs (smoke: one date, one lead).
#   smoke: sbatch --qos=acc_debug --time=00:30:00 --export=ALL,SET=s24w1,CD_DATES=20240901,CD_LEADS=24,CD_REG_CKPT=..,CD_RES_CKPT=.. cd_predict_mn5.sbatch
#   set:   sbatch --export=ALL,SET=s24w1,CD_REG_CKPT=..,CD_RES_CKPT=.. cd_predict_mn5.sbatch
#SBATCH --job-name=cd_m5_pred
#SBATCH --account=ehpc01
#SBATCH --partition=acc
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/projects/ehpc01/ecm800825/sandbox/20261127-corrdiff-mn5/logs/%x_%j.out
set -euo pipefail
ulimit -c 0
source /gpfs/projects/ehpc01/ecm800825/sandbox/20261127-corrdiff-mn5/kit/cd_env_mn5.sh
: "${SET:?}" "${CD_REG_CKPT:?}" "${CD_RES_CKPT:?}"
echo "start $(date -u) job $SLURM_JOB_ID host $(hostname) SET=$SET kit $(cat $CD_KIT/KIT_SHA)"
echo "reg $CD_REG_CKPT"; echo "res $CD_RES_CKPT"; echo "dates ${CD_DATES:-all} leads ${CD_LEADS:-all}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
cd $CD_REPO/examples/weather/corrdiff
rc=0
torchrun --standalone --nproc_per_node=4 $CD_KIT/cd_predict.py --cfg $CD_CONF_DIR/config_training_e2v4${CD_CONF_SUFFIX}_diffusion.yaml \
  --reg $CD_REG_CKPT --res $CD_RES_CKPT --inputs $CD/sets/$SET/in --out $CD/sets/$SET/out \
  --dates "${CD_DATES:-}" --leads "${CD_LEADS:-}" || rc=$?
echo "[predict] rc=$rc $(date -u) outputs $(ls $CD/sets/$SET/out/cdout_*.npz 2>/dev/null | wc -l)"
exit $rc
