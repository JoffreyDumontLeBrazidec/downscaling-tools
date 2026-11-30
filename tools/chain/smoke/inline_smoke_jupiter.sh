#!/bin/bash
# Smoke of the inline SCREEN-TC (30 Nov 2026, docs decision_rate s10, review item 2). Run on a Jupiter LOGIN node:
#   bash inline_smoke_jupiter.sh setup     # 0 GPU-h: chain root, GL512 450k links, CHAIN.reads, refs check
#   bash inline_smoke_jupiter.sh submit    # sbatch inline_smoke_jupiter.sbatch (2 nodes x 4 GH200, 2 h) -- OWNER WORD
#   bash inline_smoke_jupiter.sh audit     # after the job: pause/resume order, FLAG/NO FLAG line, acceptance test
# The "training" is the CPU toy trainer of tools/chain/tests (it only has to be killed and resumed); the screen is
# REAL: GL512 450k EMA-2000 drawn by xset_inline_screen.sh on 2 cyclone dates x 5 members x 6 leads, one date per node
# (~20 min, ~5 GH200-h), scored and read in the allocation. Acceptance: its tc_members.csv equals the standard kit's
# GL512_450k row (members 1-5, same dates, same seeds) within 1e-3 (xset_inline_accept.py).
# SCOPE (review 30 Nov 10:18 UTC): this smoke licenses FINAL-export use only (e.g. FS-242 g1e4 500k). Mid-chain use needs
# a second smoke with the REAL trainer (GPU memory freed after SIGTERM, MLflow run re-attached, step continuity, one
# writer), on the owner's word, before any paper chain.
set -euo pipefail
S=${INLINE_SMOKE_DIR:-/e/data1/jureap-data/ecmwf/users/jdumont/agent-work/20261130-inline-screen}
T=$S/downscaling-tools                  # checkout of the PR branch (clean, pushed)
XK=/e/data1/jureap-data/ecmwf/users/jdumont/agent-work/20261116-extremes-set   # stores/in of XSET-1
XOUT=/e/data1/jureap-data/ecmwf/users/jdumont/outputs/xset1_20261116
G=/e/data1/jureap-data/ecmwf/users/jdumont/outputs/checkpoint_nm50_global/db_global_512_300k/7bb77ac91f5f444e9132cd133713c0c3
R=$S/chain; DATES="${INLINE_SMOKE_DATES:-}"
tcdates() { awk -F, 'NR>1 && ($2=="TC"||$2=="both"){print $1}' $T/kits/20261116-extremes-set/lists/dates_xset1.csv | head -2 | tr '\n' ' '; }
case "${1:?setup|submit|audit}" in
setup)
  [[ -z "$(git -C $T status --porcelain)" ]] || { echo "FATAL $T has local changes"; exit 2; }
  [[ -f $G/inference-ema2000-anemoi-by_step-epoch_449-step_450000.ckpt && -f $G/anemoi-by_step-epoch_449-step_450000.ckpt ]] \
    || { echo "FATAL GL512 450k files missing in $G"; exit 2; }
  for f in tc_cases.csv GL512_450k/tc_members.csv ENS9/tc_members.csv; do
    [[ -s $XOUT/inline_refs/$f ]] || { echo "FATAL $XOUT/inline_refs/$f missing (copy from Atos W/scores, lists)"; exit 2; }; done
  [[ -e $R ]] && { echo "FATAL $R exists (old smoke): use another INLINE_SMOKE_DIR"; exit 2; }
  mkdir -p $R/run1 $S/logs
  module load Stages/2025 GCCcore/.13.3.0 Python/3.12.3 >/dev/null 2>&1 || true
  python3 $T/tools/chain/chain_state.py init --root $R
  ln -s $G/inference-ema2000-anemoi-by_step-epoch_449-step_450000.ckpt $R/run1/
  ln -s $G/anemoi-by_step-epoch_449-step_450000.ckpt $R/run1/
  python3 - "$R" <<'PY'   # toy chain resumes from 449,500 (a last.ckpt there), then adopt run1
import io, pickle, sys, zipfile
b = io.BytesIO(); pickle.dump({"global_step": 449500}, b, protocol=2)
with zipfile.ZipFile(sys.argv[1] + "/run1/last.ckpt", "w") as z: z.writestr("archive/data.pkl", b.getvalue())
PY
  python3 $T/tools/chain/chain_state.py adopt --root $R --run-id run1 --note "inline smoke"
  D=${DATES:-$(tcdates)}
  cat > $R/CHAIN.reads <<JSON
{"tag": "INLSMK", "steps": [450000], "min_age_s": 0,
 "export": "inference-ema2000-anemoi-by_step-epoch_449-step_{step06}.ckpt",
 "stages": [{"name": "fallback", "wrap": "echo inline fallback for {step} > {workdir}/FALLBACK_RAN",
             "sbatch": ["--account=gkpdm", "--partition=booster", "--nodes=1", "--time=00:05:00"]}],
 "inline": {"steps": [450000], "budget_s": 5400, "timeout_s": 4200, "restart_margin_s": 900, "quiet_s": 60, "gpus": 8,
            "cmd": ["/usr/bin/env", "XSET_SCREEN_DATES=$D",
                    "$T/kits/20261116-extremes-set/jupiter/xset_inline_screen.sh",
                    "GL512", "INLSMK", "{step}", "{export}", "{workdir}", "GL512_450k"]}}
JSON
  python3 $T/tools/chain/chain_reads.py check --root $R
  echo "SETUP_OK root=$R dates=$D kit=$(git -C $T rev-parse --short HEAD)" ;;
submit)
  sbatch --parsable --output=$S/logs/%x-%j.out $T/tools/chain/smoke/inline_smoke_jupiter.sbatch $R $T ;;
audit)
  echo "== VERDICT"; cat $R/VERDICT 2>/dev/null || echo "NO VERDICT FILE"
  echo "== TRAIN.log"; cat $R/TRAIN.log
  echo "== CHAIN.log (reads)"; grep 'reads:' $R/CHAIN.log
  python3 - "$R" <<'PY'
import sys
L = [l.split() for l in open(sys.argv[1] + "/TRAIN.log")]
k = [l[0] for l in L]
ok = k.count("start") == 2 and "killed" in k and k[-1] == "end" and int(L[[i for i, w in enumerate(k) if w == "start"][1]][1]) >= 450000
print("ORDER_PASS" if ok else "ORDER_FAIL", k)
PY
  D=$(grep -o 'XSET_SCREEN_DATES=[0-9 ]*' $R/CHAIN.reads | cut -d= -f2 | tr ' ' ',' | sed 's/,$//')
  python3 $T/kits/20261116-extremes-set/xset_inline_accept.py --inline $XOUT/scores_inline/INLSMK_450k_SCRTC/tc_members.csv \
    --standard $XOUT/inline_refs/GL512_450k/tc_members.csv --dates "$D" ;;
esac
