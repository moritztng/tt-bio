#!/usr/bin/env bash
# Run per-op HOST + DEVICE wall census on Galaxy .33 for all 4 models in parallel.
# LAW 1219E: 4 lanes -> 64 // 4 = 16 threads per lane.
set -u
B=/home/ttuser/bxf
T=$B/bxf-ragged
O=$B/artifacts/bxf-ragged/census1
PY=/home/ttuser/bzg/env/bin/python3
mkdir -p "$O"
: > "$O/chain.log"

export TT_BIO_CACHE=/home/ttuser/bzg/cache
export BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_BIO_OPENDDE_V2=${TT_BIO_OPENDDE_V2:-/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt}
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16
export PYTHONPATH=$T

run_lane() {
  local chip=$1 model=$2 tag=$3
  shift 3
  (
    cd "$T" || exit 1
    export TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip TT_BIO_LEASE_HOLDER=worker:bxf-ragged
    export TT_METAL_CACHE=$T/.metal-cache-c$chip
    mkdir -p "$TT_METAL_CACHE"
    echo "$(date -u +%FT%TZ) START c$chip $tag ($model) load=$(cut -d' ' -f1 /proc/loadavg)" >> "$O/chain.log"
    timeout 3600 "$PY" perf/bxf_ragged/op_census.py --model "$model" --data "$B/spd-data" \
      --with-sync --out "$O/$tag.json" "$@" > "$O/$tag.log" 2>&1
    rc=$?
    echo "$(date -u +%FT%TZ) DONE c$chip $tag rc=$rc" >> "$O/chain.log"
  ) &
}

run_lane 4 mol1 mol1 --inputs 28VJ,9TY2
run_lane 5 opendde-v2 opendde-v2 --inputs 28VJ,9TY2
run_lane 6 esmfold2-fast esmfold2-fast --inputs 28VJ,9TY2
run_lane 7 rfd4 rfd4 --designs 1

wait
echo "$(date -u +%FT%TZ) ALL_DONE" >> "$O/chain.log"
