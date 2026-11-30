#!/bin/bash
# One-time setup + first submission of the Jupiter overlap proof (needs the owner's word for the sbatch).
# Usage on a Jupiter login node: bash overlap_smoke_jupiter_setup.sh <dir> [min_writer_age_s=1200]
# Plan: segments of 40 min, fake trainer 100 steps/min to 4000 (40 min of "training" in total), min writer age
# 20 min: a successor that starts earlier yields (requeues itself with --begin); later, it takes over at the
# writer's next checkpoint (<= 60 s). Expected: 1-3 handovers, cost <= 2 nodes x ~1.5 h = 12 GH200-h.
set -eo pipefail
DIR=${1:?dir}; MINAGE=${2:-1200}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DIR/logs" "$DIR/root"
cp "$HERE"/overlap_smoke_body.sh "$HERE"/overlap_smoke_jupiter.sbatch "$HERE"/overlap_smoke_audit.py "$DIR/"
rm -rf "$DIR/chain"; mkdir -p "$DIR/chain"; cp "$HERE"/../*.py "$HERE"/../*.sh "$DIR/chain/"
git -C "$HERE" rev-parse HEAD > "$DIR/chain/COMMIT"
python3 "$DIR/chain/chain_state.py" init --root "$DIR/root" --note "Jupiter overlap proof (throw-away)"
echo "0 $MINAGE" > "$DIR/root/CHAIN.overlap"
cd "$DIR" && sbatch --parsable overlap_smoke_jupiter.sbatch
