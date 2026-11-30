#!/bin/bash
#SBATCH --job-name=boxread_eval
#SBATCH --account=DestE_340_26
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu/logs/%x-%j.out
# Scoring of the array's predictions (afterany): refuses unless all 30 dates x 6 leads are present.
set -uo pipefail
ulimit -c 0
L=/leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu
source $L/kit/env.sh
OUT=$L/out/$RUN_LABEL
n=$(ls $OUT/predictions/predictions_2023*_step0[1-7][0-9].nc 2>/dev/null | wc -l)
echo "[eval] start=$(date -u +%FT%TZ) prediction files=$n/180"
if [[ $n -ne 180 ]]; then
  echo "[eval] FATAL expected 180 files (30 dates x 6 leads); failed tasks: grep -L 'rc=0 check_rc=0' $L/logs/boxread-*.out"
  echo "[summary] rc=2 eval_not_run"; exit 2
fi
cd $L/downscaling-tools
python -m eval.cli evaluate --lane o320_o1280_e2_tp --host leonardo_box --only precip_read,box_spectra,obs_points --no-tp-maps \
  --predictions-dir $OUT/predictions --run-label $RUN_LABEL --output-dir $OUT/eval
rc=$?
echo "[summary] rc=$rc end=$(date -u +%FT%TZ)"; exit $rc
