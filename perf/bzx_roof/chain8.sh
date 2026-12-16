#!/bin/bash
# bzx-trunk-roof chain8: R4m built (trimul_t2gz), op-level check vs float64 + interleaved timing, after chain7, benchlock.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
cd "$WT" || exit 1
while pgrep -f "bash perf/bzx_roof/chain7.sh" > /dev/null; do sleep 30; done
echo "[chain8] r4m_check start $(date -u +%FT%TZ)"
rm -f perf/bzx_roof/out/r4m_check.jsonl
bash /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-roof -- \
  timeout 1500 /home/ttuser/tt-bio-dev/env/bin/python perf/bzx_roof/r4m_check.py --out perf/bzx_roof/out/r4m_check.jsonl \
  > perf/bzx_roof/out/r4m_check.log 2>&1
echo "[chain8] r4m_check rc=$? $(date -u +%FT%TZ)"
