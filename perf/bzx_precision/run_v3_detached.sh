#!/usr/bin/env bash
set -euo pipefail
cd /home/ttuser/.coworker/wt/bzx-precision-graded
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$PWD"
export TT_VISIBLE_DEVICES=2
export TT_BIO_LEASE_CARDS=2
export TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded
PY=/home/ttuser/tt-bio-dev/env/bin/python

echo "=== $(date -u +%FT%TZ) START probe_dit_w8_only.py ==="
$PY perf/bzx_precision/probe_dit_w8_only.py || echo "probe_dit_w8_only exited $?"

echo "=== $(date -u +%FT%TZ) START ab_clean_v3.py ==="
$PY perf/bzx_precision/ab_clean_v3.py
echo "=== $(date -u +%FT%TZ) ALL DONE ==="
