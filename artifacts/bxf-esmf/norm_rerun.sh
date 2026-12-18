#!/bin/bash
# bxf-esmf: the normal-mode grade's s512-g1 leg lost card 1 to another row mid-chain. norm_grade.sh skips
# every leg that already has 44+ warm reps, so re-running it behind the current chain redoes that leg only.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
WAIT_PID=$1
LOG=$WT/artifacts/bxf-esmf/grade_norm/run.log
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 120; done
echo "=== norm rerun (s512-g1) $(date -u +%FT%TZ) ===" >> "$LOG"
exec "$WT/artifacts/bxf-esmf/norm_grade.sh"
