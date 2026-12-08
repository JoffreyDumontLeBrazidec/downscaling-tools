#!/bin/bash
# 7 Dec 2026, Jupiter LOGIN node (CPU, no Slurm): GL512_450k station-point rows of a 2024 month from the MI npz draws, all 20
# leads (12..240), with the same mi_to_rows.py (kit ac324c2, checkout agent-work/20261125-s24-set) and ENS9 templates as S24
# (jup_rows12.sh of 30 Nov). 6 date groups in parallel, 4 threads each. Writes <OUT>/rows/GL512_450k/predictions_<d>_step<LLL>.nc.
# Usage: bash m24_jup_rows.sh <set: j24|jul24> [ROW=GL512_450k]. Ends ROWS_DONE <set> n=<files> (want ndates x 20).
set +u
SET=${1:?set}; ROW=${2:-GL512_450k}
case $SET in j24) M=202401 ;; jul24) M=202407 ;; n23) M=202311 ;; *) echo "FATAL set $SET"; exit 2 ;; esac
J=/e/data1/jureap-data/ecmwf/users/jdumont
K=$J/agent-work/20261125-s24-set/downscaling-tools/kits/20261117-baselines/s25/mi_to_rows.py
OUT=$J/outputs/${SET}_20261207; MI=$J/outputs/month_inference_$SET/rows/$ROW; mkdir -p $OUT/logs
source /e/software/default/configs/modules.sh 2>/dev/null; module load Stages/2025 GCCcore/.13.3.0 Python/3.12.3 >/dev/null 2>&1
PY=$J/venvs/.ds/bin/python
export XSET_LEADS=12,24,36,48,60,72,84,96,108,120,132,144,156,168,180,192,204,216,228,240 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TZ=UTC
n=$(date -u -d "${M}01 +1 month -1 day" +%d); D=$(for i in $(seq -w 1 $n); do echo -n "$M$i "; done)
nt=$(ls $OUT/rows/ENS9/predictions_*.nc | wc -l); [ "$nt" -eq $((n * 20)) ] || { echo "ROWS_FAIL templates $nt of $((n * 20))"; exit 1; }
echo "START $SET $ROW $(date -u +%FT%TZ) $(hostname) kit $(git -C $(dirname $K) rev-parse --short HEAD)" > $OUT/rows_$ROW.status
set -- $D; g=0
while [ $# -gt 0 ]; do
  a=""; for k in 1 2 3 4 5 6; do [ $# -gt 0 ] && { a="$a --date $1"; shift; }; done
  $PY $K --mi $MI --templates $OUT/rows/ENS9 --out $OUT $a --label $ROW > $OUT/logs/rows_${ROW}_$g.log 2>&1 &
  g=$((g + 1))
done
wait
c=$(ls $OUT/rows/$ROW/predictions_*.nc 2>/dev/null | wc -l)
echo "ROWS_DONE $SET n=$c want=$((n * 20)) $(date -u +%FT%TZ)" >> $OUT/rows_$ROW.status; tail -1 $OUT/rows_$ROW.status
