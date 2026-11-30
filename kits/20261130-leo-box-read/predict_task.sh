#!/bin/bash
# One date of the E2 box read on one A100: eval.cli predict, all leads, MEMBERS draws, nothing else.
# Env in: CKPT (base ckpt, inference-ema2000-<name> beside it), RUN_LABEL, DATE (or SLURM_ARRAY_TASK_ID), MEMBERS, STEPS.
set -uo pipefail
ulimit -c 0
L=/leonardo_work/DestE_340_26/users/jdumontl/sandbox/20261130-box-read-1gpu
source $L/kit/env.sh
DATES=(20230101 20230111 20230122 20230201 20230212 20230226 20230304 20230314 20230325 20230404
       20230415 20230425 20230506 20230516 20230527 20230606 20230617 20230627 20230708 20230718
       20230729 20230808 20230822 20230829 20230909 20230919 20230930 20231010 20231021 20231031)
DATE=${DATE:-${DATES[$SLURM_ARRAY_TASK_ID]}}
MEMBERS=${MEMBERS:-1,2,3,4,5,6,7,8,9,10}
STEPS=${STEPS:-12,24,36,48,60,72}
NM=$(echo "$MEMBERS" | tr ',' '\n' | wc -l)
OUT=$L/out/$RUN_LABEL; T=$OUT/tasks/$DATE
mkdir -p $T $OUT/predictions $OUT/gpumon
echo "[task] job=${SLURM_JOB_ID:-} array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} node=$(hostname) date=$DATE members=$MEMBERS steps=$STEPS ckpt=$CKPT start=$(date -u +%FT%TZ)"
cd $L/downscaling-tools && echo "[task] tools=$(git rev-parse --short HEAD) dirty=$(git status --short | wc -l)"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -l 5 > $OUT/gpumon/${DATE}_${SLURM_JOB_ID:-x}.csv 2>/dev/null &
MON=$!
t0=$(date +%s)
python -m eval.cli predict --lane o320_o1280_e2_flowmap_edm30 --host leonardo_box --checkpoint "$CKPT" \
  --opt predict.ema=ema2000 --dates "$DATE" --steps "$STEPS" --members "$MEMBERS" --output-dir "$T" 2>&1 \
  | while IFS= read -r line; do printf '%s %s\n' "$(date -u +%H:%M:%S)" "$line"; done
rc=${PIPESTATUS[0]}
t1=$(date +%s)
kill $MON 2>/dev/null
peak=$(awk -F', ' '{if ($2+0>m) m=$2+0} END {print m+0}' $OUT/gpumon/${DATE}_${SLURM_JOB_ID:-x}.csv)
python $L/kit/check_files.py $T/predictions "$DATE" "$STEPS" "$NM"; crc=$?
if [[ $rc == 0 && $crc == 0 ]]; then for f in $T/predictions/predictions_${DATE}_step*.nc; do ln -sf "$f" $OUT/predictions/; done; fi
NL=$(echo "$STEPS" | tr ',' '\n' | wc -l)
echo "[summary] rc=$rc check_rc=$crc date=$DATE wall_s=$((t1-t0)) s_per_member_lead=$(( (t1-t0) / (NM*NL) )) nvsmi_peak_MiB=$peak end=$(date -u +%FT%TZ)"
[[ $rc == 0 && $crc == 0 ]]
