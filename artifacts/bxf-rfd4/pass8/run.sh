#!/bin/bash
# bxf-rfd4 pass 8: the row's best measured configuration, priced as one cell, on qb1 card 0.
#
# bxf-orchestrator took the qb2 timing window for bxf-esmf after width1 (its landed win outranks a
# second reading of a documented ceiling), so this runs on qb1's own benchlock instead. Card 0 was
# free and is this row's fanout; the pairs never cross a box, so the ratios stand even though qb1's
# absolute seconds are not qb2's.
#
# Legs, all through pass 6's leg script (one acquire, board Finding 9):
#   stack.json       the four Wormhole-only trimul levers AS A STACK, at b16 and sample width 8 -
#                    the packing and the width that passes 4 and 5 actually measured fastest. Pass 3
#                    screened them one at a time on qb2; a stack is approved as a stack.
#   trace_*.json     trunk_trace at the page cell, ABBA over four processes.
#   tracebatch_*.json  trunk_trace at b16, the cell the bar is read on.
#   usage: run.sh [card]   env: WAITPID=<pid to chain behind>
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
export OUT=$WT/artifacts/bxf-rfd4/pass8
LOG=$OUT/run.log
CARD=${1:-0}
WAITFILE=${WAITFILE:-}
WAITPID=${WAITPID:-0}
[ -n "$WAITFILE" ] && [ -s "$WAITFILE" ] && WAITPID=$(cat "$WAITFILE")
cd "$WT" || exit 1
mkdir -p "$OUT"
if [ "$WAITPID" != 0 ]; then
  echo "=== $(date -u +%FT%TZ) waiting for pid $WAITPID (pass 7, the grade) to finish" >> "$LOG"
  for _ in $(seq 1 480); do kill -0 "$WAITPID" 2>/dev/null || break; sleep 30; done
fi
echo "=== $(date -u +%FT%TZ) asking for the qb1 benchlock, card $CARD" >> "$LOG"
TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-rfd4 \
  /home/ttuser/.coworker/scripts/benchlock.sh worker:bxf-rfd4 -- \
  bash "$WT/artifacts/bxf-rfd4/pass6/legs.sh" b16 8 16 4 >> "$LOG" 2>&1
echo "=== rc=$? $(date -u +%FT%TZ) pass 8 exited" >> "$LOG"
