#!/bin/bash
#SBATCH --job-name=m24_scan
#SBATCH --qos=nf
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
# 8 Dec 2026: station tp scan of a month set whose dates the XSET-1 scan (2024-2025) does not cover (N23). Reads only.
# Same script as kits/20261116-extremes-set/scan_station_tp.sbatch, output in the set's own root ($M24_SCAN), never in the XSET-1 folder.
# Usage: sbatch -o <root>/logs/%x-%j.out m24_scan.sbatch <set> <START yyyymmdd> <END yyyymmdd>   (N23: n23 20231101 20231210)
set -eu
K=$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")"); [[ -f $K/m24_env.sh ]] || { K=/ec/res4/scratch/ecm5702/agent-work/20261207-mi24-score/kit; [[ "${1:-}" == n23 ]] && K=/ec/res4/scratch/ecm5702/agent-work/20261208-mi-n23/kit; }
source $K/m24_env.sh "$1"; START=${2:?start}; END=${3:?end}
TOOLS=$M24_ROOT/dt_branch
module load python3 vtb ecmwf-toolbox
export TMPDIR=$M24_ROOT/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR" "$M24_SCAN"
date -u
PYTHONPATH=$TOOLS python3 "$TOOLS/kits/20261116-extremes-set/scan_station_tp.py" --start "$START" --end "$END" --out "$M24_SCAN"
ls -l "$M24_SCAN"; echo "M24_SCAN_DONE $M24_SET $START $END $(date -u +%FT%TZ)"
