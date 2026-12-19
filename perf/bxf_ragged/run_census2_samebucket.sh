#!/usr/bin/env bash
# Same-bucket novel-length census on Galaxy .33: 28VJ (559 tok, bucket 576) -> 9LV4 (555 tok, bucket 576).
# Isolates unbucketed ragged-shape recompiles on target 2 when bucket 576 is already warm.
# LAW 1219E: 3 lanes -> 64 // 3 = 21 threads per lane.
set -u
B=/home/ttuser/bxf
T=$B/bxf-ragged
O=$B/artifacts/bxf-ragged/census2_samebucket
PY=/home/ttuser/bzg/env/bin/python3
mkdir -p "$O"
: > "$O/chain.log"

export TT_BIO_CACHE=/home/ttuser/bzg/cache
export BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_BIO_OPENDDE_V2=${TT_BIO_OPENDDE_V2:-/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt}
export OMP_NUM_THREADS=21 MKL_NUM_THREADS=21 OPENBLAS_NUM_THREADS=21 NUMEXPR_NUM_THREADS=21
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
      --out "$O/$tag.json" "$@" > "$O/$tag.log" 2>&1
    rc=$?
    echo "$(date -u +%FT%TZ) DONE c$chip $tag rc=$rc" >> "$O/chain.log"
  ) &
}

run_lane 4 mol1 mol1 --inputs 28VJ,9LV4
run_lane 5 opendde-v2 opendde-v2 --inputs 28VJ,9LV4
run_lane 6 esmfold2-fast esmfold2-fast --inputs 28VJ,9LV4

wait
echo "$(date -u +%FT%TZ) ALL_DONE" >> "$O/chain.log"
