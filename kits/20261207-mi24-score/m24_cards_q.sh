#!/bin/bash
# 7 Dec 2026 = cards_q.sh of the S24 rescore for one 2024 month: GL512 450k vs input ENS (eefo pf 1-10, O320) and vs 9 km ENS
# (enfo pf 1-10, O1280), HAND-MADE cards (eval.cli station scores, quaver way, PR 65) rendered by quaver 3.8.1. Not official
# (no prepml). Run by m24_score_q.sbatch. Usage: PY=<python3> bash m24_cards_q.sh <set>
set -eu
K=$(dirname "$(readlink -f "$0")"); source $K/m24_env.sh "$1"
PY=${PY:?}; N=$M24_N; W=$M24_W; cd $N; mkdir -p cards_q; export TMPDIR=${TMPDIR:-$N/tmp}; mkdir -p $TMPDIR
G=$N/scores_q/GL512_450k/scores_per_date.csv; E=$N/scores_q/ENS9/scores_per_date.csv
SC=spread_q; head -1 $G | tr , '\n' | grep -qx spread_q || SC=spread
LEADS=24,48,72,96,120,144,168,192,216,240; REG=europe,n.hem,tropics,s.hem
D0=${M24_DATES%% *}; D1=${M24_DATES##* }
card() { # name expname exprow expcsvs ctlname ctlrow ctlcsvs title
  $PY $W/csv_to_scorecard_cache_v3.py --exp $2=$4 --exp-row $3 --ctl $5=$7 --ctl-row $6 --regions $REG --leads $LEADS \
     --weighting station_density --radius 0 --spread-col $SC --rows ecmwf --tp-hours 12 --out cards_q/$1 > cards_q/$1.convert.log 2>&1
  module load quaver/3.8.1 >/dev/null 2>&1
  ( cd cards_q; quaver /home/ecm5702/agent-work/official_chain/mis25_route_b/render_card.py --title "$8" \
     --experiments class=rd,expver=$2,stream=enfo,date=$D0/to/$D1,time=0 --controls class=rd,expver=$5,stream=enfo \
     --steps 24/48/72/96/120/144/168/192/216/240 --domains europe/n.hem/tropics/s.hem --scope_file $1_scope.json \
     --cache_load $1_cache.json.gz --output $1.html > $1.render.log 2>&1 )
  for s in rmsef fcrps spread; do $PY $W/read_cache.py cards_q/$1_cache.json.gz $s 1,2,3,4,5,6,7,8,9,10 > cards_q/$1_${s}_table.txt 2>&1 || true; done
  echo "CARD $1 $(ls -s cards_q/$1.html)"
}
T="SYNOP, $M24_MONTH (48r1), $M24_NDATES starts: HAND-MADE card, eval.cli station scores (quaver way, PR 65) rendered by quaver"
card ${M24_SET}q_gl512_450k_vs_input GL512_450k model $G INPUT input $G "GL512 450k vs input ENS (eefo pf 1-10, O320), $T"
card ${M24_SET}q_gl512_450k_vs_ens9  GL512_450k model $G ENS9 model $E "GL512 450k vs 9 km ENS (enfo pf 1-10, O1280), $T"
echo M24_CARDS_DONE $M24_SET
