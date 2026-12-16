#!/bin/bash
# bzx-trunk-roof chain7: R4m op-level price (T1 without g_out, T2 with a second GEMM, T2 LN cost), after chain6, benchlock.
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
cd "$WT" || exit 1
while pgrep -f "bash perf/bzx_roof/chain6.sh" > /dev/null; do sleep 30; done
echo "[chain7] r4m start $(date -u +%FT%TZ)"
rm -f perf/bzx_roof/out/r4m_price.jsonl
bash /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-roof -- \
  timeout 1500 /home/ttuser/tt-bio-dev/env/bin/python perf/bzx_roof/r4m_price.py --out perf/bzx_roof/out/r4m_price.jsonl \
  > perf/bzx_roof/out/r4m_price.log 2>&1
echo "[chain7] r4m rc=$? $(date -u +%FT%TZ)"
