#!/usr/bin/env bash
# Run 9 on qb1 card 2: V6 breakdown + BH 13x10 minimal_matmul sweep + depth=3 Trunk V7 A/B.
set -euo pipefail

CARD="${1:?usage: run9_qb1.sh <card> <out_dir>}"
OUT="${2:?usage: run9_qb1.sh <card> <out_dir>}"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="/home/ttuser/tt-bio-dev/env/bin/python"
WEIGHTS="/home/ttuser/rfd4-bundle"

mkdir -p "$OUT"
export PATH="$HOME/.local/bin:/home/ttuser/.tenstorrent-venv/bin:/home/ttuser/tt-bio-dev/env/bin:$PATH"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
export TT_BIO_LEASE_HOLDER="worker:rfn-bh-small-r9"
export TT_BIO_LEASE_TIMEOUT="${TT_BIO_LEASE_TIMEOUT:-1500}"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$REPO"
export TT_BIO_RFD4_BH_SMALL_FAST=1

echo "$(date -u +%FT%TZ) === Run 9 start host=$(hostname) card=$CARD load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
timeout 3600 "$PY" "$REPO/perf/rfd4/g2small/probe_run9.py" \
  --weights "$WEIGHTS" \
  --out-dir "$OUT"
echo "$(date -u +%FT%TZ) === Run 9 done ==="
