#!/bin/bash
# bxf-of3 pass 6: does replaying the 48-block Pairformer from a capture cut the wall?
# Pass 4 measured 70 % of both the normal and the fast fold as main-thread CPU at a pinned
# 1350 MHz, and 62.5 % of those samples are ttnn's per-op dispatch wrapper. `of3_trunk_trace`
# is the only lever in reach that removes dispatch rather than device math.
# Paired arms, baseline first, same process shape for both, one benchlock acquisition each.
# The digest matters as much as the wall: a replay that is not bit-exact is a bug, not a trade.
# The trace region override is not optional -- "openfold3" reserves 64 MiB for the diffusion
# step, and a 48-block capture is RFD4-trunk sized, so without it the capture is refused and
# the arm quietly measures the eager path (the refusal is printed, read the log for it).
# usage: trace1_run.sh <card> <grant>
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=$1; GRANT=$2
OUT=$WT/artifacts/bxf-of3/trace1
LOG=$OUT/card$CARD.log
cd "$WT" || exit 1
mkdir -p "$OUT"
arm () {
  name=$1; levers=$2; region=$3; shift 3
  echo "=== $(date -u +%FT%TZ) card $CARD arm $name levers='$levers' region='$region'" >> "$LOG"
  env TT_VISIBLE_DEVICES="$CARD" TT_BIO_LEASE_CARDS="$GRANT" TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      ${levers:+TT_BIO_LEVERS="$levers"} ${region:+TT_BIO_TRACE_REGION_MB="$region"} \
    timeout 1800 "$HOME/.coworker/scripts/benchlock.sh" worker:bxf-of3 -- \
      "$PY" perf/bxf_of3/bh_screen.py --one --name "$name" --out "$OUT/$name.json" \
        --repeat 3 "$@" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $name" >> "$LOG"
}
arm base_normal   ""                 ""
arm n_trunk_trace "+of3_trunk_trace" 192
arm base_fast     ""                 ""  --fast
arm f_trunk_trace "+of3_trunk_trace" 192 --fast
echo "ALL DONE card $CARD $(date -u +%FT%TZ)" >> "$LOG"
