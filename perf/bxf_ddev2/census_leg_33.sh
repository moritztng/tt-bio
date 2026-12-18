#!/usr/bin/env bash
# bxf-ddev2: one edm_sample census leg at width, via perf/bxf_ddev2/subprof.py.
# Usage: census_leg_33.sh <chip> <width> <mps|def> [families]
set -u
CHIP=$1 W=$2 MPS=$3 FAM=${4:-sampler,trunk,refiner,conf}
WT=/home/ttuser/bxf/ddev2-mps
CACHE_TREE=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/census33
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$CACHE_TREE/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$WT" || exit 1

TAG="census_w${W}_mps${MPS}_c${CHIP}"
LOG="$OUT/${TAG}.log"
for _ in $(seq 1 540); do
  pgrep -f "[b]ench.py .*--chip $CHIP " > /dev/null || break
  sleep 10
done
echo "=== START $(date -u +%FT%TZ) chip=$CHIP w=$W mps=$MPS fam=$FAM ===" >> "$LOG"
if [ "$MPS" = "def" ]; then
  timeout 10800 "$PY" perf/bxf_ddev2/subprof.py --out "$OUT/${TAG}.json" --size 512 --fast \
      --samples "$W" --families "$FAM" >> "$LOG" 2>&1
else
  timeout 10800 "$PY" perf/bxf_ddev2/subprof.py --out "$OUT/${TAG}.json" --size 512 --fast \
      --samples "$W" --mps "$MPS" --families "$FAM" >> "$LOG" 2>&1
fi
rc=$?   # before any command substitution
echo "=== END $(date -u +%FT%TZ) chip=$CHIP w=$W mps=$MPS rc=$rc ===" >> "$LOG"
