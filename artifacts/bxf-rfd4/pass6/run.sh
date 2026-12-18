#!/bin/bash
# bxf-rfd4 pass 6: the four-lever trimul stack at the fastest measured configuration, plus
# `trunk_trace` at the page cell, in ONE benchlock acquire. Chained behind pass 5 so the
# configuration is read from what passes 4 and 5 actually measured (perf/bxf/rfd4_pick.py),
# not from what they were expected to measure.
#   usage: run.sh [card] [reps]   env: WAITPID=<pid of pass 5>
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=${1:-0}; REPS=${2:-4}
OUT=$WT/artifacts/bxf-rfd4/pass6
LOG=$OUT/run.log
WAITPID=${WAITPID:-0}
cd "$WT" || exit 1
mkdir -p "$OUT"
if [ "$WAITPID" != 0 ]; then
  echo "=== $(date -u +%FT%TZ) waiting for pid $WAITPID (pass 5, the sample width) to finish" >> "$LOG"
  for _ in $(seq 1 1440); do kill -0 "$WAITPID" 2>/dev/null || break; sleep 30; done
fi
"$PY" perf/bxf/rfd4_pick.py --rate "$WT/artifacts/bxf-rfd4/rate1/result.json" \
                            --width "$WT/artifacts/bxf-rfd4/width1/result.json" > "$OUT/config.sh" 2>> "$LOG"
cat "$OUT/config.sh" >> "$LOG"
. "$OUT/config.sh"
echo "=== $(date -u +%FT%TZ) asking for benchlock, card $CARD, pack $PACK width ${WIDTH:-auto} $DESIGNS designs $REPS reps" >> "$LOG"
TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-rfd4 \
  /home/ttuser/.coworker/scripts/benchlock.sh worker:bxf-rfd4 -- \
  bash "$OUT/legs.sh" "$PACK" "${WIDTH:-}" "$DESIGNS" "$REPS" >> "$LOG" 2>&1
echo "=== rc=$? $(date -u +%FT%TZ) pass 6 exited" >> "$LOG"
