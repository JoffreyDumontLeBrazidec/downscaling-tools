#!/bin/bash
# 7 Dec 2026: submit the Atos control chain of a 2024 month, from <root>/<set> (holds xset_set.env; Atos drops the caller's env):
#   cache v1 (xset_station_cache.sbatch, points of the rows) and cache v2q (m24_cache_v2q.sbatch, scoring),
#   9 km ENS GRIB per 3 dates (s24_retrieve_truth.sbatch: od enfo pf 1-10 + cf, steps 12..240),
#   ENS9 rows per 2 dates (xset_rows.sbatch: points, ENS9 + input + truth row files) afterok its retrieval and cache v1.
# Every job logs to <N>/logs (the #SBATCH --output lines of the kit point to other sets). Account from SBATCH_ACCOUNT
# (ecaifs: ecrdmomu sits near the nf 100-job limit). Ids -> <N>/state/jobs_controls.txt. DRY=1 prints the sbatch lines only.
# Usage: cd <root>/<set> && SBATCH_ACCOUNT=ecaifs bash ../kit/m24_submit_controls.sh <set>
set -eu
K=$(dirname "$(readlink -f "$0")"); source $K/m24_env.sh "$1"; N=$M24_N
[[ "$(pwd -P)" == "$(cd $N && pwd -P)" && -f xset_set.env ]] || { echo "FATAL run from $N (xset_set.env)"; exit 2; }
[[ -f lists/dates_${M24_SET}.csv ]] || { echo "FATAL lists/dates_${M24_SET}.csv missing (m24_setup.sh)"; exit 2; }
n=$(ls stores/in | wc -l); [ "$n" -eq $M24_NDATES ] || { echo "FATAL stores linked $n of $M24_NDATES"; exit 2; }
XK=$N/downscaling-tools/kits/20261116-extremes-set; SK=$N/downscaling-tools/kits/20261117-baselines/s24
O="-o $N/logs/%x-%j.out"; S="sbatch --parsable"; [[ "${DRY:-0}" == 1 ]] && S="echo DRY sbatch"
J=$N/state/jobs_controls.txt; echo "# $(date -u +%FT%TZ) set $M24_SET account ${SBATCH_ACCOUNT:-default}" >> $J
c1=$($S $O --job-name=m24_cache_v1_$M24_SET --time=12:00:00 $XK/xset_station_cache.sbatch lists/dates_${M24_SET}.csv); echo "cache_v1 $c1" | tee -a $J
c2=$($S $O --job-name=m24_cache_v2q $K/m24_cache_v2q.sbatch $M24_SET); echo "cache_v2q $c2" | tee -a $J
set -- $M24_DATES; declare -A RET
while [ $# -gt 0 ]; do g="$1"; shift; for k in 1 2; do [ $# -gt 0 ] && { g="$g $1"; shift; }; done
  r=$($S $O --job-name=m24_ret_${g%% *} $SK/s24_retrieve_truth.sbatch $g); echo "ret $r $g" | tee -a $J
  for d in $g; do RET[$d]=$r; done
done
dep1=${c1}; [[ "${DRY:-0}" == 1 ]] && dep1=C1
set -- $M24_DATES
while [ $# -gt 0 ]; do g="$1"; shift; [ $# -gt 0 ] && { g="$g $1"; shift; }
  deps=$(for d in $g; do echo ${RET[$d]}; done | sort -u | paste -sd:); [[ "${DRY:-0}" == 1 ]] && deps=RET
  w=$($S $O --job-name=m24_rows_${g%% *} --time=16:00:00 --dependency=afterok:$deps:$dep1 $XK/xset_rows.sbatch $g); echo "rows $w $g" | tee -a $J
done
echo "SUBMIT_CONTROLS_DONE $M24_SET $(date -u +%FT%TZ)" | tee -a $J
