#!/bin/bash
# Read-on-export smoke on real Slurm, CPU only, no torch (30 Nov 2026, docs ledger 168 I1).
# A toy chain 0 -> 3000 (classic afterany segments, 1000 steps each, an export every 1000 steps that lands while the
# segment still trains) with CHAIN.reads registering steps 1000 and 3000: read -> score (afterok) -> verdict (wrap,
# afterok) -> record (afterany). Step 3000's score stage is made to FAIL on purpose: its verdict must be cancelled and
# its VERDICT line must say NO VERDICT. Run on the login node:
#   bash reads_smoke.sh <smoke_dir> <sbatch option>...
#   AG:       bash reads_smoke.sh $SCRATCH/reads_smoke_ag --account=ecaifs --partition=gpu --qos=ng --gpus-per-node=0 --time=00:15:00
#   AC:       bash reads_smoke.sh $SCRATCH/reads_smoke_ac --qos=nf --time=00:15:00
#   MN5:      bash reads_smoke.sh <dir> --account=ehpc01 --qos=gp_ehpc --nodes=1 --ntasks=1 --cpus-per-task=2 --time=00:15:00
#   Leonardo: bash reads_smoke.sh <dir> --account=DestE_340_26 --partition=lrd_all_serial --ntasks=1 --cpus-per-task=1 --time=00:15:00
#   Jupiter:  bash reads_smoke.sh <dir> --account=e-sta-destine --partition=booster --time=00:15:00
# Then, after about 10-30 min: bash reads_smoke.sh <smoke_dir> --audit
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="${1:?smoke dir}"; shift
if [[ "${1:-}" == --audit ]]; then
  R="$D/root"; ok=1
  python3 "$D/chain/chain_reads.py" status --root "$R" || true
  grep -q "step=1000 VERDICT toy step 1000: PASS" "$R/VERDICT" 2>/dev/null || { echo "AUDIT FAIL: no PASS line for 1000"; ok=0; }
  grep -q "step=3000 NO VERDICT" "$R/VERDICT" 2>/dev/null || { echo "AUDIT FAIL: no NO VERDICT line for 3000"; ok=0; }
  [[ -f "$R/reads/step_2000/stages.txt" ]] && { echo "AUDIT FAIL: unregistered step 2000 was read"; ok=0; }
  [[ -f "$R/reads/step_3000/verdict/verdict.json" ]] && { echo "AUDIT FAIL: verdict of 3000 ran after a failed score"; ok=0; }
  grep -q "^read " "$R/reads/step_1000/stages.txt" && grep -q "^score " "$R/reads/step_1000/stages.txt" \
    || { echo "AUDIT FAIL: stages of 1000 incomplete"; ok=0; }
  # the step-1000 read was submitted by the segment that wrote the export, while it still trained
  s1=$(grep -m1 "reads: step 1000 submitted" "$R/CHAIN.log" | awk '{print $2}')
  echo "step 1000 submitted by $s1; segments:"; grep -E "resolve|next queued" "$R/CHAIN.log" | tail -8
  (( ok )) && echo "AUDIT PASS" || { echo "AUDIT FAILED"; exit 1; }
  exit 0
fi
[[ $# -gt 0 ]] || { echo "give the sbatch options of a short CPU job"; exit 2; }
[[ -e "$D" ]] && { echo "$D exists; use a new folder"; exit 2; }
mkdir -p "$D/root" "$D/logs"
cp -r "$HERE/.." "$D/chain"; rm -rf "$D/chain/tests/__pycache__"
cp "$HERE/../tests/toy_export_train.py" "$HERE/../tests/toy_stage.sh" "$D/"
R="$D/root"
python3 "$D/chain/chain_state.py" init --root "$R" --note "read-on-export smoke $(date -u +%FT%TZ)"
mkdir -p "$R/reads/step_3000"; touch "$R/reads/FAIL_score_3000"
# stage job file: the toy stage, with this cluster's options; FAIL_<name>_<step> makes that stage fail
{ echo "#!/bin/bash"; for o in "$@"; do echo "#SBATCH $o"; done
  cat <<'B'
set -eo pipefail
name=$1 wd=$2 step=$3
[[ -f "$wd/../FAIL_${name}_${step}" ]] && { echo "smoke stage $name step $step fails on purpose" >&2; exit 1; }
B
  echo "bash $D/toy_stage.sh \"\$@\""; } > "$D/stage.sbatch"
# training body: classic chain with read on export; the toy trainer sleeps 90 s after each export
{ echo "#!/bin/bash"; for o in "$@"; do echo "#SBATCH $o"; done; echo "#SBATCH --output=$D/logs/seg-%j.out"
  cat <<B
set -eo pipefail
export CHAIN_TOOLS=$D/chain CHAIN_PY=python3 KERNEL_GUARD_PY=python3 CHAIN_PREFLIGHT=0 CHAIN_READS_EVERY=30
source \$CHAIN_TOOLS/chain_segment.sh
chain_takeover $R
chain_resolve $R 3000
chain_next_auto $R
chain_fence $R
chain_reads_start $R
set +e
TOY_SLEEP=90 TOY_EXPORT_AGE=0 python3 $D/toy_export_train.py $R "\$CHAIN_RUN_ID" "\$CHAIN_EXPECT_STEP" 1000
rc=\$?
set -e
chain_reads_stop $R
chain_record $R
exit \$rc
B
} > "$D/body.sbatch"
opts=$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@")
cat > "$R/CHAIN.reads" <<J
{"tag": "SMOKE", "steps": [1000, 3000], "min_age_s": 20,
 "stages": [
  {"name": "read",  "job": "$D/stage.sbatch", "args": ["read", "{workdir}", "{step}", "{export}"]},
  {"name": "score", "job": "$D/stage.sbatch", "args": ["score", "{workdir}", "{step}"]},
  {"name": "verdict", "wrap": "bash $D/toy_stage.sh verdict {workdir} {step}", "sbatch": $opts}
 ]}
J
python3 "$D/chain/chain_reads.py" check --root "$R"
cd "$D" && j=$(sbatch --parsable body.sbatch) && echo "submitted first segment $j; audit in ~15-30 min: bash $0 $D --audit"
