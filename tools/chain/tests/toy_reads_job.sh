#!/bin/bash
# A self-submitting segment with read on export (chain_reads_start/stop) around toy_export_train.py, which adds
# $TOY_INC steps and writes an EMA export every $TOY_EXPORT_EVERY steps. Usage: toy_reads_job.sh <ckpt_root> <end_step>
set -eo pipefail
source "$TOY_CHAIN_TOOLS/chain_segment.sh"
CKPT_ROOT="$1" END_STEP="$2"
chain_resolve "$CKPT_ROOT" "$END_STEP"
chain_next "$CKPT_ROOT"
chain_reads_start "$CKPT_ROOT"
set +e
"$CHAIN_PY" "$TOY_CHAIN_TOOLS/tests/toy_export_train.py" "$CKPT_ROOT" "$CHAIN_RUN_ID" "$CHAIN_EXPECT_STEP" "${TOY_INC:-1000}"
rc=$?
set -e
chain_reads_stop "$CKPT_ROOT"
chain_record "$CKPT_ROOT"
exit $rc
