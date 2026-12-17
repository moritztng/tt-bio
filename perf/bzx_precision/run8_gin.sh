#!/usr/bin/env bash
# run8: price trimul_gin_hifi2 properly. bzx-orchestrator read -0.378 s a fold off screen_main2; my op-level
# device-synced probe reads -0.008..-0.022 s for the same lever, so one of the two is noise. 6-pair benchlocked
# interleaved ABBA on the page cell settles it, on NORMAL and on top of N_PREC. Chained behind run7 so the
# accuracy grades keep the card first.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
PY=/home/ttuser/tt-bio-dev/env/bin/python
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

for _ in $(seq 1 240); do [ -s "$P/run7.done" ] && break; sleep 60; done
[ -s "$P/run7.done" ] || { echo "$(date -u +%FT%TZ) run7 never finished, not starting run8"; exit 1; }

echo "$(date -u +%FT%TZ) run8 start (gin ABBA)"
bash /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- \
  env PYTHONPATH="$WT" TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 \
      TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
      timeout 2400 "$PY" "$P/ab_v5_gin.py"
echo "$(date -u +%FT%TZ) run8 rc=$?"
date -u +%FT%TZ > "$P/run8.done"
