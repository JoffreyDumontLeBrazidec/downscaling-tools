#!/bin/bash
# Toy inline screen: toy_inline_cmd.sh <workdir> <step> <export>. Fails when <workdir>/../FAIL_inline exists.
# Writes <workdir>/inline/FLAG (first line = the flag) and records the training state it saw.
set -eo pipefail
wd=$1 step=$2
[[ -f "$wd/../FAIL_inline" ]] && { echo "toy inline fails" >&2; exit 1; }
mkdir -p "$wd/inline"
echo "inline step=$step export=$3 job=${SLURM_JOB_ID:-} train_pid_files=$(ls "$wd/../../.chain_reads/" | grep -c '\.pid$' || true)" >> "$wd/inline/seen.txt"
sleep "${TOY_INLINE_S:-0.5}"
echo "SCREEN FLAG: toy step $step WORTH A FULL ROW" > "$wd/inline/FLAG"
