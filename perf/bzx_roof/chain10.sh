#!/bin/bash
# bzx-trunk-roof chain10 (card 2): R2a op probe, the ending tri-att z^T tail with the built tail levers. After chain9, benchlock.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
cd "$WT" || exit 1
O=perf/bzx_roof/out
while kill -0 2481080 2>/dev/null; do sleep 20; done
echo "[chain10] r2a start $(date -u +%FT%TZ)"
rm -f $O/r2a_tailt.jsonl
bash /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-roof -- \
  timeout 1200 /home/ttuser/tt-bio-dev/env/bin/python perf/bzx_roof/r2a_tailt.py $O/r2a_tailt.jsonl > $O/r2a_tailt.log 2>&1
echo "[chain10] r2a rc=$? $(date -u +%FT%TZ)"
touch $O/chain10.done
