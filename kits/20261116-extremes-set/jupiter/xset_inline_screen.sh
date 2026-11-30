#!/bin/bash
# SCREEN-TC INSIDE THE TRAINING ALLOCATION (30 Nov 2026, docs epics/misc/20261130_decision_rate.md s10, design
# epics/misc/support/20261130_decision_rate/G_inline_screen_design.md). Called by tools/chain/chain_reads.py "inline"
# while the chain's training srun is stopped; never beside a running trainer. One draw per node (1 node x 4 GH200, the
# shape of xset_predict.sbatch), the 22 cyclone dates split over the nodes, then cyclone scoring (numpy) and the screen
# read (pandas) on this node. Writes <WORKDIR>/inline/FLAG = "SCREEN FLAG: ... row=<ROW>" (a flag, never a verdict).
# Usage (CHAIN.reads "inline" cmd):
#   xset_inline_screen.sh <MODEL> <ROW_PREFIX> <STEP> <EXPORT> <WORKDIR> [ROW_PREFIX of the reference rows ...]
#   MODEL       jupiter/models/<MODEL>.env (smoked before: XOUT/smoke/MODEL_<MODEL>_PASS, or GL512)
#   ROW_PREFIX  row = <ROW_PREFIX>_<STEP/1000>k_SCRTC
#   EXPORT      the EMA export of STEP (inference-ema2000-...); the raw by-step file of STEP must lie beside it
# Environment: XSET_SCREEN_DATES "d1 d2" (smoke only: a PARTIAL screen, no flag), XSET_INLINE_REFS (dir holding
# <ROW>/tc_members.csv of the reference rows and ENS9/; one copy of Atos W/scores, see design s7.5),
# XSET_INLINE_NODES (default: every node of the job).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); KIT=$(cd "$HERE/.." && pwd)
model=${1:?model} pre=${2:?row prefix} step=${3:?step} export=${4:?export} wd=${5:?workdir}; shift 5
refs_rows=("$@"); [[ ${#refs_rows[@]} -gt 0 ]] || refs_rows=(GL512_450k)
row=${pre}_$((step / 1000))k_SCRTC
XOUT=${XSET_JOUT:-/e/data1/jureap-data/ecmwf/users/jdumont/outputs/xset1_20261116}
REFS=${XSET_INLINE_REFS:-$XOUT/inline_refs}
mkdir -p "$wd/inline"; out=$wd/inline
say() { echo "[inline] $* $(date -u +%FT%TZ)"; }
fail() { say "INLINE_FAIL $*"; exit 1; }
t0=$(date +%s)
[[ -n "${SLURM_JOB_ID:-}" ]] || fail "not inside a Slurm job"
[[ $model == GL512 || -f $XOUT/smoke/MODEL_${model}_PASS ]] || fail "model $model never smoked (xset_row.sh --smoke-only first)"
S6=$(printf %06d "$step")
raw=$(ls "$(dirname "$export")"/anemoi-by_step-epoch_*-step_$S6.ckpt 2>/dev/null | head -1)
[[ -f "$export" && -n "$raw" ]] || fail "export $export or its raw by-step file missing"
[[ -s $REFS/tc_cases.csv ]] || fail "no $REFS/tc_cases.csv (copy of Atos lists, design s7.5)"
# 1. row definition (sha256 of the weights); the same export again is a no-op
EMA_FILE=$export RAW_FILE=$raw XSET_SCREEN=TC bash "$HERE/xset_define_row.sh" "$row" "$model" "$step" || fail "define $row"
# 2. dates and nodes
if [[ -n "${XSET_SCREEN_DATES:-}" ]]; then read -r -a dates <<< "$XSET_SCREEN_DATES"
else mapfile -t dates < <(awk -F, 'NR>1 && $1 ~ /^[0-9]{8}$/ && ($2 == "TC" || $2 == "both") {print $1}' "$KIT/lists/dates_xset1.csv"); fi
mapfile -t nodes < <(scontrol show hostnames "${XSET_INLINE_NODES:-$SLURM_JOB_NODELIST}")
nn=${#nodes[@]}; [[ $nn -ge 1 && ${#dates[@]} -ge 1 ]] || fail "nodes=$nn dates=${#dates[@]}"
say "row=$row step=$step dates=${#dates[@]} nodes=$nn export=$export raw=$raw"
# 3. draws: date i -> node i mod nn; one xset_run.sh per node, in parallel
pids=()
for ((k = 0; k < nn; k++)); do
  cases=""
  for ((i = k; i < ${#dates[@]}; i += nn)); do
    for L in 12 24 36 48 60 72; do cases="$cases${cases:+,}${dates[$i]}:$L"; done
  done
  [[ -n "$cases" ]] || continue
  XSET_MASTER_ADDR=${nodes[$k]} \
  XSET_SRUN_OPTS="--nodes=1 --ntasks=4 --ntasks-per-node=4 --gpus-per-node=4 --cpus-per-task=16 --nodelist=${nodes[$k]} --exact" \
    bash "$HERE/xset_run.sh" "$row" predict "$cases" $((29591 + k)) > "$out/draw_${nodes[$k]}.log" 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=$?; done
t1=$(date +%s)
need=$(( ${#dates[@]} * 6 ))
n=0; for d in "${dates[@]}"; do n=$(( n + $(ls $XOUT/rows/$row/predictions_${d}*_step*.nc 2>/dev/null | wc -l) )); done
say "draws rc=$rc files=$n of $need seconds=$((t1 - t0))"
[[ $rc == 0 && $n -ge $need ]] || fail "draws rc=$rc files=$n/$need (logs $out/draw_*.log)"
# 4. cyclone scoring (numpy) and the screen read (pandas), on this node
source "$HERE/xset_runs.sh" "$row" >/dev/null && source "$HERE/xset_env.sh" >/dev/null || fail "env"
sc=$XOUT/scores_inline/$row; mkdir -p "$sc"
cd "$KIT/../.." && export PYTHONPATH="$KIT/../..:$KIT:${PYTHONPATH:-}"
timeout 1200 python "$KIT/xset_score_events.py" --pred "$XOUT/rows/$row" --label "$row" \
  --tc-cases "$REFS/tc_cases.csv" --tc-only --out "$sc" > "$out/score.log" 2>&1 || fail "score (log $out/score.log)"
echo "$row files=$n screen=TC inline_job=$SLURM_JOB_ID kit=$(git -C "$KIT" rev-parse --short HEAD) $(date -u +%FT%TZ)" > "$sc/SCORE_DONE"
rargs=(); for r in "${refs_rows[@]}"; do [[ -s $REFS/$r/tc_members.csv ]] && rargs+=(--ref "$r=$REFS/$r"); done
[[ ${#rargs[@]} -gt 0 ]] || fail "no reference tc_members.csv under $REFS (${refs_rows[*]})"
ens=(); [[ -s $REFS/ENS9/tc_members.csv ]] && ens=(--ens "$REFS/ENS9")
timeout 600 python "$KIT/xset_screen_read.py" --screen "$row=$sc" "${rargs[@]}" "${ens[@]}" \
  --dates "$KIT/lists/dates_xset1.csv" --out "$out/read" > "$out/read.log" 2>&1 || fail "read (log $out/read.log)"
flag=$(grep -m1 'SCREEN FLAG' "$out/read/screen_read.md" | sed 's/^- //')
[[ -n "$flag" ]] || fail "no SCREEN FLAG line in $out/read/screen_read.md"
t2=$(date +%s)
echo "$flag row=$row draw_s=$((t1 - t0)) score_read_s=$((t2 - t1)) scores=$sc read=$out/read/screen_read.md" > "$out/FLAG"
say "INLINE_DONE $(cat "$out/FLAG")"
