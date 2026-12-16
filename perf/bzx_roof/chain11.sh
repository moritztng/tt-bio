#!/bin/bash
# bzx-trunk-roof chain11 (card 2): R1a follow-ups after chain10, benchlock: bf16 whole-grid plan at K block 4/2/1, then
# both plans with the ending variant's transpose_a (bf16 + bfp8), then bf16 K-block arms with transpose_a.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
cd "$WT" || exit 1
O=perf/bzx_roof/out
while kill -0 2497564 2>/dev/null; do sleep 20; done
for m in k ta kta; do
  bash /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-roof -- \
    timeout 900 /home/ttuser/tt-bio-dev/env/bin/python perf/bzx_roof/r1a_mm.py $O/r1a_mm_$m.json $m > $O/r1a_mm_$m.log 2>&1
  echo "[chain11] r1a $m rc=$? $(date -u +%FT%TZ)"
done
touch $O/chain11.done
