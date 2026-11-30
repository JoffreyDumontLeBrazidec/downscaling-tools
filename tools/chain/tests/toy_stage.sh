#!/bin/bash
# Toy read stage: toy_stage.sh <name> <workdir> <step> [export]. Fails when <workdir>/../FAIL_<name> exists.
# The verdict stage writes <workdir>/verdict/verdict.json with a VERDICT line.
set -eo pipefail
name=$1 wd=$2 step=$3
[[ -f "$wd/../FAIL_$name" ]] && { echo "toy stage $name fails" >&2; exit 1; }
mkdir -p "$wd"; echo "$name step=$step export=${4:-} cwd=$PWD job=${SLURM_JOB_ID:-}" >> "$wd/stages.txt"
if [[ $name == verdict ]]; then
  mkdir -p "$wd/verdict"
  printf '{"line": "VERDICT toy step %s: PASS 3/3 gates", "row": "toy"}\n' "$step" > "$wd/verdict/verdict.json"
fi
