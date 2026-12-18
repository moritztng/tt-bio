#!/bin/bash
# Wait for the card-2 A/B list to finish, then run the two reach probes on card 2.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
OUT=$WT/artifacts/bxf-esmf/ab1
PY=/home/ttuser/tt-bio-dev/env/bin/python3
cd "$WT" || exit 1
for _ in $(seq 1 600); do
  grep -q "^ALL DONE card 2" "$OUT/card2.log" 2>/dev/null && break
  sleep 20
done
for mode in normal fast; do
  echo "=== $(date -u +%FT%TZ) reach $mode" >> "$OUT/reach.log"
  TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=0,2 TT_BIO_LEASE_HOLDER=worker:bxf-esmf \
    timeout 2400 "$PY" "$OUT/reach.py" "$OUT/reach-$mode.json" "$mode" >> "$OUT/reach.log" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) reach $mode" >> "$OUT/reach.log"
done
echo "ALL DONE reach $(date -u +%FT%TZ)" >> "$OUT/reach.log"
