#!/bin/bash
# 19 Dec 2026 (ledger 198/205): README steps 4-7 for one model row of a 2024 month, unattended. Run ON ac6-101 under nohup
# (Jupiter ssh master; sbatch to Atos). 4: ENS9 templates -> Jupiter (skipped when the sorted name+size lists already match);
# 5: station rows on the Jupiter login node (copy of m24_jup_rows.sh, takes ROW); 6: rows -> Atos; 7: sbatch m24_score_row.
# Stops at the first failed gate. Usage: nohup bash m24_chain_row.sh <set> <ROW> > <N>/logs/chain_<ROW>.log 2>&1 &
# Ends CHAIN_SUBMITTED <set> <ROW> job=<id>.
set -eu
K=$(dirname "$(readlink -f "$0")"); source $K/m24_env.sh "$1"; ROW=${2:?row}; N=$M24_N; want=$((M24_NDATES * 20))
JR=$M24_J/agent-work/20261207-mi24-score/m24_jup_rows.sh
echo "CHAIN_START $M24_SET $ROW $(date -u +%FT%TZ) $(hostname)"
nmi=$(ssh jupiter "ls $M24_JMI/$ROW/2024*/pred_*.npz 2>/dev/null | wc -l"); [ "$nmi" -eq $want ] || { echo "CHAIN_FAIL npz $nmi of $want"; exit 1; }
(cd $N/rows/ENS9 && stat -c '%n %s' predictions_*.nc | sort) > $N/logs/ens9_list_atos.txt
ssh jupiter "cd $M24_JOUT/rows/ENS9 2>/dev/null && stat -c '%n %s' predictions_*.nc | sort" > $N/logs/ens9_list_jupiter.txt || true
if cmp -s $N/logs/ens9_list_atos.txt $N/logs/ens9_list_jupiter.txt; then echo "ENS9 already on Jupiter (LISTS_EQUAL)"
else bash $K/m24_ens9_to_jupiter.sh $M24_SET | tee $N/logs/ens9_copy.log | tail -2; grep -q LISTS_EQUAL $N/logs/ens9_copy.log || { echo "CHAIN_FAIL ens9 copy"; exit 1; }; fi
echo "STEP5 $(date -u +%FT%TZ)"; ssh jupiter "bash $JR $M24_SET $ROW" | tail -1 | tee $N/logs/jup_rows_$ROW.txt
grep -q "ROWS_DONE $M24_SET n=$want " $N/logs/jup_rows_$ROW.txt || { echo "CHAIN_FAIL jupiter rows"; exit 1; }
echo "STEP6 $(date -u +%FT%TZ)"; bash $K/m24_rows_from_jupiter.sh $M24_SET $ROW | tee $N/logs/rows_back_$ROW.log
grep -q LISTS_EQUAL $N/logs/rows_back_$ROW.log && grep -q "n=$want " $N/logs/rows_back_$ROW.log || { echo "CHAIN_FAIL rows back"; exit 1; }
cd $N; id=$(SBATCH_ACCOUNT=ecaifs sbatch --parsable -o $N/logs/%x-%j.out $K/m24_score_row.sbatch $M24_SET $ROW)
echo "CHAIN_SUBMITTED $M24_SET $ROW job=$id $(date -u +%FT%TZ)"
