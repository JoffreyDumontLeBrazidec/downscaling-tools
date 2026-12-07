#!/bin/bash
# 7 Dec 2026: build the Atos work folder of a 2024 month (XSET_WORK = <root>/<set>) for its control rows and scores.
# Needs: <root>/dt_branch = worktree of downscaling-tools at this kit's commit, <root>/dt_main = worktree at main 51bf4c0,
# <root>/kit -> dt_branch/kits/20261207-mi24-score. Writes xset_set.env, links the MI input stores (no rebuild) and the S24
# orography, makes the lists (dates, TC cases, rain events) with make_s24_lists.py --month. Prints a diff against the S24
# xset_set.env: read it before any sbatch. Writes nothing outside <root>/<set>. Usage: bash m24_setup.sh <set>
set -eu
K=$(dirname "$(readlink -f "$0")"); source $K/m24_env.sh "$1"; N=$M24_N; R=$M24_ROOT
mkdir -p $N/logs $N/state $N/grib $N/stores/in $N/stores/check $N/lists $N/cache $N/rows $N/tmp
[ -e $N/downscaling-tools ] || ln -s $R/dt_branch $N/downscaling-tools
cat > $N/xset_set.env <<EOT
# 2024 month $M24_SET ($M24_MONTH, 48r1), written by m24_setup.sh $(date -u +%FT%TZ)
export XSET_WORK=$N
export XSET_LEADS=$M24_LEADS
export XSET_LISTS=$N/lists
export XSET_CACHE=$N/cache/${M24_SET}_v1
export XSET_JOUT=$M24_JOUT
EOT
echo "== diff vs S24 xset_set.env (expect only paths/set names to differ; copy any other S24 variable by hand)"
diff <(grep -o '^export [A-Z_]*' $M24_S24N/xset_set.env | sort) <(grep -o '^export [A-Z_]*' $N/xset_set.env | sort) || true
grep '^export' $M24_S24N/xset_set.env
nok=0
for d in $M24_DATES; do
  [ -f $M24_MI/stores/check/in_$d.done ] || { echo "MISSING MI store check in_$d.done"; continue; }
  ln -sfn $M24_MI/stores/in/$d.zarr $N/stores/in/$d.zarr; ln -sf $M24_MI/stores/check/in_$d.done $N/stores/check/; nok=$((nok + 1))
done
echo "stores linked $nok of $M24_NDATES"
for o in $M24_S24N/grib/orography_O320_eefo_*.grib; do ln -sf $o $N/grib/; done
sc=$(ls -d $M24_S24N/scan* 2>/dev/null | head -1); ib=$(ls $M24_S24N/*ibtracs*extract*.csv.gz $M24_S24N/lists/*ibtracs*.csv.gz 2>/dev/null | head -1)
echo "scan dir: ${sc:-NOT FOUND} ibtracs: ${ib:-NOT FOUND} (S24 make_s24_lists inputs; find them in the S24 log if not found)"
if [[ -n "$sc" && -n "$ib" ]]; then
  module load python3 >/dev/null 2>&1 || true
  python3 $R/dt_branch/kits/20261117-baselines/s24/make_s24_lists.py --ibtracs $ib --scan $sc --out $N/lists --month $M24_MONTH --tag $M24_SET
  cat $N/lists/${M24_SET}_lists.json | head -12
fi
echo "SETUP_DONE $M24_SET $(date -u +%FT%TZ)"
