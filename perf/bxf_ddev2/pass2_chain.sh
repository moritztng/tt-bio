#!/usr/bin/env bash
# Wait for a running pid (if any) to exit, then start the pass-2 job for this chip. One chip per call.
set -u
CHIP=$1 MODE=$2 WAITPID=${3:-0}
WT=/home/ttuser/bxf/bxf-ddev2-xn8
LOG=$WT/artifacts/bxf-ddev2/pass2/chain_c${CHIP}.log
mkdir -p "$(dirname "$LOG")"
echo "$(date -u +%FT%TZ) chain chip=$CHIP mode=$MODE waitpid=$WAITPID" >> "$LOG"
if [ "$WAITPID" != 0 ]; then
  for _ in $(seq 1 480); do kill -0 "$WAITPID" 2>/dev/null || break; sleep 30; done
fi
echo "$(date -u +%FT%TZ) launching chip=$CHIP mode=$MODE" >> "$LOG"
exec bash "$WT/perf/bxf_ddev2/fast_pass2_33.sh" "$CHIP" "$MODE"
