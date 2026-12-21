#!/usr/bin/env bash
set -euo pipefail
# Phase 2 synced split attribution for rfn-bh-nontrunk-gap on qb2.
# Usage: bash perf/rfd4/bh_nontrunk_gap/run_qb2.sh <card> <tree_dir> <out_dir>
CARD="${1:?card required}"
TREE="${2:?tree dir required}"
OUT="${3:?out dir required}"
WEIGHTS="${WEIGHTS:-/home/ttuser/rfd4-bundle}"
PY="${PY:-/home/ttuser/tt-bio-dev/env/bin/python}"
INP="${INP:-/home/ttuser/rfn-census/inputs}"

mkdir -p "$OUT"
export TT_VISIBLE_DEVICES="$CARD"
export PYTHONPATH="$TREE"

run_case() {
  local name="$1" spec="$2" batch="$3" lw="$4"
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $name (b=$batch lw=$lw) ==="
  timeout -s INT -k 30 600 env -u TT_BIO_LEVERS "$PY" \
    "$TREE/perf/rfd4/bh_nontrunk_gap/split.py" \
    --spec "$INP/$spec" \
    --weights "$WEIGHTS" \
    --batch "$batch" \
    --lane-width "$lw" \
    --sync-stages \
    --heads-on-card \
    --out "$OUT/$name"
}

run_case "512_b4_l4"   "pdl1-512.yaml" 4   4
run_case "256_b32_l16" "pdl1-256.yaml" 32  16
run_case "256_b32_l32" "pdl1-256.yaml" 32  32
run_case "128_b128_l64" "pdl1-128.yaml" 128 64
run_case "128_b128_l128" "pdl1-128.yaml" 128 128
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) SPLIT_ALL_DONE ==="
