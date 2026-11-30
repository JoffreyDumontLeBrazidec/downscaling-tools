#!/bin/bash
# A segment with an inline read: the body loop of chain_segment.sh "Inline read". Usage: toy_inline_job.sh <root> <end>
set -eo pipefail
source "$TOY_CHAIN_TOOLS/chain_segment.sh"
CKPT_ROOT="$1" END_STEP="$2"
chain_resolve "$CKPT_ROOT" "$END_STEP"
chain_reads_start "$CKPT_ROOT"
chain_reads_inline "$CKPT_ROOT"
set +e
while :; do
  "$CHAIN_PY" "$TOY_CHAIN_TOOLS/tests/toy_inline_train.py" "$CKPT_ROOT" "$CHAIN_RUN_ID" "$CHAIN_EXPECT_STEP" \
      "${TOY_SEG_END:-$END_STEP}" &
  chain_reads_train_pid "$CKPT_ROOT" $!
  wait $!; rc=$?
  chain_reads_train_pid "$CKPT_ROOT" ""
  chain_reads_paused "$CKPT_ROOT" || break
  chain_reads_inline "$CKPT_ROOT"
  chain_record "$CKPT_ROOT"
  set -e; chain_resolve "$CKPT_ROOT" "$END_STEP"; set +e
done
set -e
chain_reads_stop "$CKPT_ROOT"
chain_record "$CKPT_ROOT"
exit $rc
