#!/bin/bash
# bzx-trunk-roof chain6: R1a op-level probe retry (chain5 timed out in the benchlock queue; timeout now wraps the run only).
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
cd "$WT" || exit 1
echo "[chain6] r1a start $(date -u +%FT%TZ)"
bash /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-roof -- \
  timeout 1500 /home/ttuser/tt-bio-dev/env/bin/python perf/bzx_roof/r1a_mm.py perf/bzx_roof/out/r1a_mm.json \
  > perf/bzx_roof/out/r1a_mm.log 2>&1
echo "[chain6] r1a rc=$? $(date -u +%FT%TZ)"
