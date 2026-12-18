#!/bin/bash
# bxf-of3 pass 6b: the trunk trace on this row's own chip (qb2 card 2).
# Phase P (no lock): does the capture happen, and is the replay bit-exact against its own baseline?
#   Walls here are co-tenanted and provisional; main-thread CPU is the reading that survives the box.
# Phase T (ONE benchlock acquire for all four arms, board Finding 9): the timed cell, only if every
#   P arm captured and matched its baseline digest. A replay that moves the digest is a bug, not a trade.
# usage: trace2_run.sh <card>
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=$1
OUT=$WT/artifacts/bxf-of3/trace2
LOG=$OUT/run.log
cd "$WT" || exit 1
mkdir -p "$OUT/parity" "$OUT/timed"
arm () {  # dir name levers region repeat [--fast]
  d=$1; name=$2; levers=$3; region=$4; rep=$5; shift 5
  echo "=== $(date -u +%FT%TZ) $d/$name levers='$levers' region='$region'" >> "$LOG"
  env TT_VISIBLE_DEVICES="$CARD" TT_BIO_LEASE_CARDS="$CARD" TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      ${levers:+TT_BIO_LEVERS="$levers"} ${region:+TT_BIO_TRACE_REGION_MB="$region"} \
    timeout 1500 "$PY" perf/bxf_of3/bh_screen.py --one --name "$name" --out "$OUT/$d/$name.json" \
      --repeat "$rep" "$@" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $d/$name" >> "$LOG"
}
four () {
  arm "$1" base_normal   ""                 ""  "$2"
  arm "$1" n_trunk_trace "+of3_trunk_trace" 192 "$2"
  arm "$1" base_fast     ""                 ""  "$2" --fast
  arm "$1" f_trunk_trace "+of3_trunk_trace" 192 "$2" --fast
}
if [ "${PHASE:-PT}" != "T" ]; then
  four parity 2
  "$PY" perf/bxf_of3/trace_parity.py "$OUT/parity" >> "$LOG" 2>&1 || { echo "PARITY FAILED, no timed phase" >> "$LOG"; exit 3; }
  grep -q "of3 pairformer: captured" "$LOG" || { echo "NO CAPTURE LINE, no timed phase" >> "$LOG"; exit 4; }
fi
echo "=== $(date -u +%FT%TZ) timed phase: one benchlock acquire" >> "$LOG"
env BENCHLOCK_WAIT_S=10800 "$HOME/.coworker/scripts/benchlock.sh" worker:bxf-of3 -- \
  env PHASE=T bash -c "$(declare -f arm four); WT=$WT PY=$PY CARD=$CARD OUT=$OUT LOG=$LOG; cd $WT; four timed 4" >> "$LOG" 2>&1
echo "ALL DONE rc=$? $(date -u +%FT%TZ)" >> "$LOG"
