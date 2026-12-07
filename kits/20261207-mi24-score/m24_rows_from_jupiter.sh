#!/bin/bash
# 7 Dec 2026: bring the GL512_450k station-point rows of a 2024 month from Jupiter to Atos. Run ON ac6-101. No delete; verify
# by sorted name+size list. Usage: bash m24_rows_from_jupiter.sh <set> [ROW=GL512_450k]. Ends ROWS_BACK_DONE ... LISTS_EQUAL.
set -eu
K=$(dirname "$(readlink -f "$0")"); source $K/m24_env.sh "$1"; ROW=${2:-GL512_450k}; N=$M24_N; mkdir -p $N/rows/$ROW
rsync -a --exclude='.*' jupiter:$M24_JOUT/rows/$ROW/ $N/rows/$ROW/
(cd $N/rows/$ROW && stat -c '%n %s' predictions_*.nc | sort) > $N/logs/${ROW}_list_atos.txt
ssh jupiter "cd $M24_JOUT/rows/$ROW && stat -c '%n %s' predictions_*.nc | sort" > $N/logs/${ROW}_list_jupiter.txt
cmp -s $N/logs/${ROW}_list_atos.txt $N/logs/${ROW}_list_jupiter.txt && echo LISTS_EQUAL || echo LISTS_DIFFER
echo "ROWS_BACK_DONE $M24_SET $ROW n=$(wc -l < $N/logs/${ROW}_list_atos.txt) want=$((M24_NDATES * 20)) $(date -u +%FT%TZ)"
