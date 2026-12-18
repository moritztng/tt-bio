#!/bin/bash
# bxf-of3 pass 4: price the HOST side of the OpenFold3 page fold, normal and fast.
# Pass 3 showed the fold slows 2.2x with the device clock pinned, so the limiter is the host.
# perf/bxf_of3/hostprof.py puts main-thread CPU, process CPU, per-thread CPU and a py-spy frame
# profile beside each fold's wall, which is what names the host cost worth cutting.
# Both arms go through benchlock.sh: qb1 carries foreign folds (RFN, SPD, shipflow), so the lock
# may warn and proceed -- the warning line is kept in the log beside every number it covers.
# usage: host1_run.sh <card> <grant>
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
SPY=/home/ttuser/.local/bin/py-spy
CARD=$1; GRANT=$2
OUT=$WT/artifacts/bxf-of3/host1
LOG=$OUT/card$CARD.log
cd "$WT" || exit 1
mkdir -p "$OUT"
run () {
  tag=$1; shift
  echo "=== $(date -u +%FT%TZ) card $CARD arm $tag" >> "$LOG"
  TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$GRANT TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
    timeout 4200 "$HOME/.coworker/scripts/benchlock.sh" worker:bxf-of3 -- \
      "$PY" perf/bxf_of3/hostprof.py --tree "$WT" --out "$OUT/$tag.json" --label "$tag" \
        --spy "$SPY" --repeat 4 "$@" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $tag" >> "$LOG"
}
run normal
run fast --fast
echo "ALL DONE card $CARD $(date -u +%FT%TZ)" >> "$LOG"
