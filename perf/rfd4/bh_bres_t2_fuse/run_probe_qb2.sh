#!/usr/bin/env bash
set -euo pipefail

CARD="${1:-2}"
OUT_DIR="${2:-/home/ttuser/scratch/rfn-bh-bres-t2-fuse/out_p1}"
SHAPES="${3:-128x4,256x4}"
MB="${4:-2}"
LOCK="/home/ttuser/spd_qb2_chip${CARD}.lock"
PY="/home/ttuser/tt-bio-dev/env/bin/python"

mkdir -p "$OUT_DIR"
export PYTHONPATH="$(pwd)"
export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_HOLDER="rfn-bh-bres-t2-fuse"

echo "START $(date -u +%Y-%m-%dT%H:%M:%SZ) card=$CARD shapes=$SHAPES mb=$MB"
flock -w 3600 "$LOCK" timeout -s INT -k 60 900 \
  "$PY" perf/rfd4/bh_bres_t2_fuse/bench_probe.py \
  --card "$CARD" \
  --shapes "$SHAPES" \
  --mb "$MB" \
  --out "$OUT_DIR/probe_c${CARD}_mb${MB}.json"
echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
