#!/bin/bash
# bxf-of3 pass 3: the two census arms a card collision took, then the TriangleAttention
# levers OpenFold3 keeps out of its Blackhole NORMAL set.
#
# cen2 put TriangleAttention at 1.856 s normal, 24 % of the fold and the only sub-block
# that answers to precision (the whole fast set takes 0.306 s off it, against 0.031 s off
# the trimul). Three levers aim there and are fast-set only:
#   triatt_hifi2    excluded from normal because a HiFi2 fp32-dest matmul is the class that
#                   hung prod OpenDDE on WORMHOLE (hifi2_allowed). We are on Blackhole.
#                   Graded on OpenFold3 only inside a 4-lever Wormhole stack, which FAILED
#                   (DockQ -0.0066); alone, on Blackhole, it has never been priced.
#   triatt_ln_b8    in a bfp8 stack that FAILED on Wormhole (dxg, DockQ -0.028). Timing
#   triatt_ln_b8g   first, because a lever that buys nothing needs no accuracy run at all.
# Timing only. NOTHING here is promoted without grading as a stack on both accuracy sets.
#
# Chip 2 is this row's lease but another row took it mid-census, so every arm retries
# rather than failing: tt_bio's device lease already waits 120 s, this adds the outer wait.
# usage: run.sh <card> <grant>
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
CARD=$1; GRANT=$2
OUT=$WT/artifacts/bxf-of3/cen3
LOG=$OUT/card$CARD.log
cd "$WT" || exit 1

run () {   # run <tag> <mode> <repeat> [args...]
  tag=$1; mode=$2; rep=$3; shift 3
  fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
  mkdir -p "$OUT/$tag"
  for try in 1 2 3 4 5 6 7 8 9 10; do
    echo "=== $(date -u +%FT%TZ) card $CARD arm $tag try $try" >> "$LOG"
    TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$GRANT TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      timeout 3600 "$PY" perf/of3_4xpd/xmodel_ab.py --model openfold3 --tree "$WT" \
        --size 512 --repeat "$rep" --label "$tag" $fastflag "$@" \
        --out "$OUT/$tag/result.json" >> "$LOG" 2>&1
    rc=$?
    echo "=== rc=$rc $(date -u +%FT%TZ) $tag try $try" >> "$LOG"
    [ $rc -eq 0 ] && return 0
    grep -q "DeviceInUseError" "$LOG" || return $rc      # a real failure is not retried
    sleep 120
  done
  return 1
}

# The arms the collision took.
run ins-n normal 3 --instrument
run ins-f fast   3 --instrument
# TriangleAttention levers, armed in NORMAL on Blackhole, ABBA-paired in-process.
run triatt_hifi2            normal 4 --ab-lever triatt_hifi2
run triatt_ln_b8            normal 4 --ab-lever triatt_ln_b8
run triatt_ln_b8g           normal 4 --ab-lever triatt_ln_b8g
run triatt_hifi2+triatt_ln  normal 4 --ab-lever triatt_hifi2,triatt_ln_b8g
# trunk_hifi2 aims at the whole 3.66 s trunk, not just the 1.86 s TriangleAttention, and is in
# neither OpenFold3 set. Same Wormhole-only hang gate (hifi2_allowed is true on Blackhole).
run trunk_hifi2             normal 4 --ab-lever trunk_hifi2
echo "ALL DONE card $CARD $(date -u +%FT%TZ)" >> "$LOG"
