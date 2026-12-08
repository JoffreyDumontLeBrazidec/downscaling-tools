#!/bin/bash
#SBATCH --job-name=m24_score_q
#SBATCH --qos=nf
#SBATCH --time=24:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=12
# 7 Dec 2026 = p_score_q.sbatch of the S24 rescore with the set as argument: rows GL512_450k and ENS9 (each file also holds
# the input row) on every date x 20 leads, main 51bf4c0 + cache <set>_v2q -> <N>/scores_q/<ROW>/, then m24_cards_q.sh.
# Gate: refuses unless both rows hold <ndates> x 20 files and the cache is done. Ends M24_Q_DONE.
# Usage: sbatch -o <N>/logs/%x-%j.out m24_score_q.sbatch <set>
set +u; ulimit -c 0
K=$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")"); [[ -f $K/m24_env.sh ]] || { K=/ec/res4/scratch/ecm5702/agent-work/20261207-mi24-score/kit; [[ "${1:-}" == n23 ]] && K=/ec/res4/scratch/ecm5702/agent-work/20261208-mi-n23/kit; }
source $K/m24_env.sh "$1"; N=$M24_N; want=$((M24_NDATES * 20))
export TMPDIR=$N/tmp/$SLURM_JOB_ID PYTHONPATH=$M24_DT TZ=UTC OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p $TMPDIR $N/scores_q $N/logs; cd $M24_DT
echo "START $M24_SET $(date -u +%FT%TZ) $(hostname) code $(git rev-parse --short HEAD)"
grep -q CACHE_V2Q_DONE $N/logs/m24_cache_v2q-*.out || { echo "M24_Q_FAIL cache ${M24_SET}_v2q not done"; exit 1; }
for L in GL512_450k ENS9; do n=$(ls $N/rows/$L/predictions_*.nc | wc -l); [ "$n" -eq $want ] || { echo "M24_Q_FAIL $L $n files, want $want"; exit 1; }; done
ls -a $N/rows/GL512_450k | grep -q '^\.predictions' && { echo "M24_Q_FAIL rsync temp file in rows/GL512_450k"; exit 1; }
dates=$(echo $M24_DATES | tr ' ' ,)
for L in GL512_450k ENS9; do
  ( $M24_PY $K/run_obs_m24_q.py $N/rows/$L $N/scores_q/$L $N/cache/${M24_SET}_v2q $dates > $N/logs/q_$L.log 2>&1 \
      && echo "OBS_DONE $L $(date -u +%FT%TZ)" || echo "OBS_FAIL $L" ) &
done
wait
PY=$M24_PY bash $K/m24_cards_q.sh $M24_SET > $N/logs/cards_q.log 2>&1 && echo "CARDS_DONE" || echo "CARDS_FAIL (see logs/cards_q.log)"
echo "M24_Q_DONE $M24_SET $(date -u +%FT%TZ)"
