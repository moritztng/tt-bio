#!/usr/bin/env bash
# run16: price the landed normal set on the page cell, benchlocked, so the family reports seconds per fold and not
# only the 200-step replay delta. 6-pair interleaved ABBA, card 0 (my grant), benchlock held so no other fleet
# timing run overlaps.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
PY=/home/ttuser/tt-bio-dev/env/bin/python
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "$(date -u +%FT%TZ) run16 start, sha $(git rev-parse --short HEAD)"
bash /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- \
  env PYTHONPATH="$WT" TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 \
      TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
      timeout 3600 "$PY" "$P/ab_v6_landed.py"
rc=$?
echo "$(date -u +%FT%TZ) run16 rc=$rc"
date -u +%FT%TZ > "$P/run16.done"
