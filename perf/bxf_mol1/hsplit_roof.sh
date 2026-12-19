#!/usr/bin/env bash
# Price `pair_swiglu_hsplit` at Mol-1's own c_z 320 / N 512 against its matmul roofline.
# A low GB/s on a FUSED kernel is not evidence of a lever (it reads x once where the chunked path
# reads it per chunk); the roofline is. See state/bxf/MOL1.md 4p/4q.
#   usage: hsplit_roof.sh <chip> [tree]
set -u
CHIP="${1:?chip}"; T="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY=${PY:-/home/ttuser/bzg/env/bin/python3}
OUT=$T/artifacts/bxf-mol1/hsplit_roof_c$CHIP
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 PYTHONPATH="$T" TT_METAL_CACHE="$T/.metal-cache-c$CHIP"
cd "$T" || exit 2
echo "START hsplit_roof c$CHIP $(date -u +%FT%TZ) tree $(git rev-parse --short HEAD)" >> "$OUT/run.log"
timeout 5400 "$PY" "$T/perf/opendde_v2/hsplit2/attr.py" --c 320 --ns 512 --attr --out "$OUT/attr.jsonl" >> "$OUT/run.log" 2>&1
rc=$?
echo "END hsplit_roof rc=$rc $(date -u +%FT%TZ)" >> "$OUT/run.log"
