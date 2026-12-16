#!/bin/bash
# bzx-trunk-roof chain9 (card 2): R4m built-lever check vs float64 + clocked timing, then the R1a matmul probe. benchlock.
# The timeout wraps only the python, never the lock queue (chain5 died rc=124 waiting in line).
set -u
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
PY=/home/ttuser/tt-bio-dev/env/bin/python
cd "$WT" || exit 1
O=perf/bzx_roof/out
echo "[chain9] r4m_check start $(date -u +%FT%TZ)"
rm -f $O/r4m_check.jsonl
bash /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-roof -- \
  timeout 1500 $PY perf/bzx_roof/r4m_check.py --reps 40 --out $O/r4m_check.jsonl > $O/r4m_check.log 2>&1
echo "[chain9] r4m_check rc=$? $(date -u +%FT%TZ)"
bash /home/ttuser/.coworker/scripts/benchlock.sh worker:bzx-trunk-roof -- \
  timeout 1500 $PY perf/bzx_roof/r1a_mm.py $O/r1a_mm.json > $O/r1a_mm.log 2>&1
echo "[chain9] r1a_mm rc=$? $(date -u +%FT%TZ)"
touch $O/chain9.done
