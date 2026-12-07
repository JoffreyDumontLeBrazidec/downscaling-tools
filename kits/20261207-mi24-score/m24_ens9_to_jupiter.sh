#!/bin/bash
# 7 Dec 2026: copy the 9 km ENS row files of a 2024 month (the templates of mi_to_rows) from Atos to Jupiter. Run ON ac6-101
# (Jupiter ssh master). ENS9 rows only: the input stores are already on Jupiter (datasets/mi_<set>_...), the points and
# histograms are not needed by mi_to_rows. rsync skips what is there; nothing is deleted. Verify by sorted name+size list,
# never du. Usage: bash m24_ens9_to_jupiter.sh <set>. Ends ENS9_COPY_DONE <set> n=<files> (want ndates x 20) and LISTS_EQUAL.
set -eu
K=$(dirname "$(readlink -f "$0")"); source $K/m24_env.sh "$1"; N=$M24_N; want=$((M24_NDATES * 20))
n=$(ls $N/rows/ENS9/predictions_*.nc | wc -l); [ "$n" -eq $want ] || { echo "ENS9_COPY_FAIL Atos has $n of $want files"; exit 1; }
ssh jupiter "mkdir -p $M24_JOUT/rows/ENS9 $M24_JOUT/rows/GL512_450k $M24_JOUT/logs"
for d in $M24_DATES; do rsync -a $N/rows/ENS9/predictions_${d}_step*.nc jupiter:$M24_JOUT/rows/ENS9/ && echo "ens9 $d $(date -u +%T)"; done
(cd $N/rows/ENS9 && stat -c '%n %s' predictions_*.nc | sort) > $N/logs/ens9_list_atos.txt
ssh jupiter "cd $M24_JOUT/rows/ENS9 && stat -c '%n %s' predictions_*.nc | sort" > $N/logs/ens9_list_jupiter.txt
cmp -s $N/logs/ens9_list_atos.txt $N/logs/ens9_list_jupiter.txt && echo LISTS_EQUAL || echo LISTS_DIFFER
echo "ENS9_COPY_DONE $M24_SET n=$(wc -l < $N/logs/ens9_list_jupiter.txt) want=$want $(date -u +%FT%TZ)"
