#!/bin/bash
#SBATCH --job-name=m24_cache_v2q
#SBATCH --qos=nf
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
# 7 Dec 2026 = p_cache_v2q.sbatch of S24 with the month as argument: station cache refetched with main 51bf4c0 (quaver way:
# tp <= 900 mm, an O1280 + an_o320 analysis columns), all days of the month, leads 12..240, then the eefo O320 48r1 height.
# Usage (any dir): sbatch -o <N>/logs/%x-%j.out m24_cache_v2q.sbatch <set>. Ends CACHE_V2Q_DONE.
set -eo pipefail
K=$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")"); [[ -f $K/m24_env.sh ]] || { K=/ec/res4/scratch/ecm5702/agent-work/20261207-mi24-score/kit; [[ "${1:-}" == n23 ]] && K=/ec/res4/scratch/ecm5702/agent-work/20261208-mi-n23/kit; }
source $K/m24_env.sh "$1"; C=$M24_N/cache/${M24_SET}_v2q
module load python3 vtb ecmwf-toolbox
export TMPDIR=$M24_N/tmp/$SLURM_JOB_ID; mkdir -p "$TMPDIR" "$C"
dates=$(echo $M24_DATES | tr ' ' ,)
cd $M24_DT; echo "[cache] set $M24_SET code $(git rev-parse --short HEAD) dates $dates $(date -u +%FT%TZ)"
python3 -m eval.cli obs fetch --dates "$dates" --leads $M24_LEADS --vars 2t,10ff,msl,tp --tp-periods 12 --box -90,90,-180,180 \
  --analysis-grids O1280,O320 --out $C
python3 -m eval.cli obs fetch --out $C --add-height o320_eefo_48r1=$M24_S24N/grib/orography_O320_eefo_48r1.grib
for v in 2t 10ff msl tp; do echo "$v rows $(wc -l < $C/obs_$v.csv) header $(head -1 $C/obs_$v.csv)"; done
echo "CACHE_V2Q_DONE $M24_SET $(date -u +%FT%TZ)"
