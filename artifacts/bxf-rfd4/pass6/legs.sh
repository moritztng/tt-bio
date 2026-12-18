#!/bin/bash
# bxf-rfd4 pass 6, inside ONE benchlock acquire (board Finding 9: bundle, the lock is the queue).
#
#   leg set 1  the four Wormhole-only trimul levers AS A STACK, paired in one process at the
#              fastest configuration passes 4 and 5 measured. Pass 3 screened them one at a time and
#              a stack is approved as a stack, never by summing legs; `trimul_t1_stats2` is left out
#              because it measured -2.5 % on Blackhole and dragged the five-lever stack to 1.029x.
#   leg set 2  `trunk_trace` at the PAGE cell, ABBA across four processes (off on on off). It is a
#              build-time lever (the trunk reads it when the capture is taken), so it cannot be a leg
#              inside one process. Page, not batch: the capture replaces dispatch, and dispatch only
#              shows where the card idles, which is the B=1 regime (bxf-of3's host-starved folds).
#              It changes no arithmetic, so the digests must match the off arm design for design.
#   usage: legs.sh <pack> <width|empty> <designs> <reps>
set -u
WT=/home/ttuser/.coworker/wt/bxf-rfd4
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=${OUT:-$WT/artifacts/bxf-rfd4/pass6}
LOG=$OUT/run.log
STACK=trimul_t1_fgmask,trimul_t1_stats,trimul_t2_psig,trimul_t1b8_near
PACK=${1:-b4}; WIDTH=${2:-}; DESIGNS=${3:-8}; REPS=${4:-4}
cd "$WT" || exit 1
WARG=()
[ -n "$WIDTH" ] && WARG=(--width "$WIDTH")

run() {   # run one leg process, logging what it was and what it returned
  echo "=== $(date -u +%FT%TZ) levers=${TT_BIO_LEVERS:-default} $*" >> "$LOG"
  "$@" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ)" >> "$LOG"
}

unset TT_BIO_LEVERS
run timeout 10800 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/stack.json" \
  --lever-legs "$STACK" --pack "$PACK" "${WARG[@]}" --reps "$REPS" --designs "$DESIGNS"

i=0
for arm in off on on off; do
  i=$((i + 1))
  if [ "$arm" = on ]; then export TT_BIO_LEVERS=+trunk_trace; else unset TT_BIO_LEVERS; fi
  run timeout 3600 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/trace_${i}_${arm}.json" \
    --legs page --reps 1 --designs 4
done

#   leg set 3  `trunk_trace` at the RATE cell, the cell the 1.5x bar is now read on
#              (state/bxf/HOSTBOUND.md section 5). Boltz-2 predicts a replay LOSES once several
#              folds are resident, because the host already has work to overlap; if that holds here
#              it is measured on this model rather than inherited, and if it does not, the lever is
#              worth more than the page arms say. Same ABBA, four processes, 8 designs an arm.
i=0
for arm in off on on off; do
  i=$((i + 1))
  if [ "$arm" = on ]; then export TT_BIO_LEVERS=+trunk_trace; else unset TT_BIO_LEVERS; fi
  run timeout 5400 "$PY" perf/bxf/rfd4_pack.py --out "$OUT/tracebatch_${i}_${arm}.json" \
    --legs "$PACK" "${WARG[@]}" --reps 1 --designs 8
done
unset TT_BIO_LEVERS
echo "=== $(date -u +%FT%TZ) pass 6 finished" >> "$LOG"
