#!/bin/bash
# bzx-trunk-roof chain5: R1a op-level probe (contraction on the whole grid), after chain4, under benchlock.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
cd "$WT" || exit 1
while pgrep -f "bash perf/bzx_roof/chain4.sh" > /dev/null; do sleep 30; done
echo "[chain5] r1a start $(date -u +%FT%TZ)"
timeout 1800 bash /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-roof -- \
  /home/ttuser/tt-bio-dev/env/bin/python perf/bzx_roof/r1a_mm.py perf/bzx_roof/out/r1a_mm.json \
  > perf/bzx_roof/out/r1a_mm.log 2>&1
echo "[chain5] r1a rc=$? $(date -u +%FT%TZ)"
