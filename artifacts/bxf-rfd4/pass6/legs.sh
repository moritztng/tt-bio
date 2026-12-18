#!/bin/bash
# bxf-rfd4 pass 8, inside ONE benchlock acquire (board Finding 9: bundle, the lock is the queue).
#
#   usage: legs.sh <pack> <width|empty> <designs> <reps>
#
# Leg order is value order, because a window can end early and the first legs must be the ones the
# verdict needs:
#   1 stack      the four Wormhole-only trimul levers AS A STACK at the packing and width that
#                measured fastest, paired in one process. Pass 3 screened them one at a time and a
#                stack is approved as a stack, never by summing legs. `trimul_t1_stats2` is left
#                out: it measured -2.5 % on Blackhole and dragged the five-lever stack to 1.029x.
#   2 tracebatch `trunk_trace` ABBA at the RATE cell, the cell the 1.5x bar is read on. Boltz-2
#                measured a replay going NEGATIVE once several folds are resident; whether that
#                holds here is measured, not inherited. Build-time lever, so one process an arm.
#   3 trace      the same lever at the PAGE cell, where the card idles most and a replay should
#                help most if it helps at all. One arm of this set (4_off) already landed at
#                1350 MHz on 2026-12-18T09:38Z.
#   4 width      the auto/8/16 width A/B again. pass 5's reading (1.0174x) was taken inside the
#                08:2xZ-09:0xZ window the orchestrator flagged as co-tenanted, and a 1-10 % noise
#                band is wider than the 1.7 % effect, so that number is direction only until this
#                leg replaces it. Last, because the finding is the engine owner's to land.
#
# Fixed this pass: leg set 2 hardcoded `--designs 8` against a b16 leg (16 designs a call), so all
# four arms exited in 0 s with "does not divide". Every leg now takes its design count from $DESIGNS
# and the packing it runs at, and a leg that cannot divide is a launch-time error here, not there.
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=${OUT:-$WT/artifacts/bxf-rfd4/pass8}
LOG=$OUT/run.log
STACK=trimul_t1_fgmask,trimul_t1_stats,trimul_t2_psig,trimul_t1b8_near
PACK=${1:-b4}; WIDTH=${2:-}; DESIGNS=${3:-16}; REPS=${4:-4}
DEADLINE=$(( $(date +%s) + ${WINDOW_S:-9000} ))   # hand the box back even if a leg set is slow
cd "$WT" || exit 1
mkdir -p "$OUT"
WARG=()
[ -n "$WIDTH" ] && WARG=(--width "$WIDTH")

run() {   # one leg process, logging what it was and what it returned
  echo "=== $(date -u +%FT%TZ) levers=${TT_BIO_LEVERS:-default} $*" >> "$LOG"
  "$@" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg)" >> "$LOG"
}
left() { [ "$(date +%s)" -lt "$DEADLINE" ]; }
skip() { echo "=== $(date -u +%FT%TZ) SKIPPED $1: past the window deadline" >> "$LOG"; }

# 1 the stack, at the measured-fastest packing and width
unset TT_BIO_LEVERS
run timeout 10800 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/stack.json" \
  --lever-legs "$STACK" --pack "$PACK" "${WARG[@]}" --reps "$REPS" --designs "$DESIGNS"

# 2 trunk_trace at the rate cell, ABBA over four processes
i=0
for arm in off on on off; do
  i=$((i + 1))
  if [ "$arm" = on ]; then export TT_BIO_LEVERS=+trunk_trace; else unset TT_BIO_LEVERS; fi
  if left; then
    run timeout 5400 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/tracebatch_${i}_${arm}.json" \
      --legs "$PACK" "${WARG[@]}" --reps 1 --designs "$DESIGNS"
  else skip "tracebatch_${i}_${arm}"; fi
done

# 3 the same lever at the page cell
i=0
for arm in off on on off; do
  i=$((i + 1))
  if [ "$arm" = on ]; then export TT_BIO_LEVERS=+trunk_trace; else unset TT_BIO_LEVERS; fi
  if left; then
    run timeout 3600 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/trace_${i}_${arm}.json" \
      --legs page --reps 1 --designs 4
  else skip "trace_${i}_${arm}"; fi
done

# 4 the width A/B again, in a lock-held window this time
unset TT_BIO_LEVERS
if left; then
  run timeout 10800 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/width2.json" \
    --width-legs auto,8,16 --reps 3 --designs "$DESIGNS"
else skip width2; fi
echo "=== $(date -u +%FT%TZ) pass 8 finished" >> "$LOG"
