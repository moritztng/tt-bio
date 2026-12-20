#!/usr/bin/env bash
# Interleaved ABBA pricing on Galaxy .33 for BXF-RAGGED:
#   A = origin/main (daf1655638) in /home/ttuser/bxf/bxf-ragged-base
#   B = wk/bxf-ragged (HEAD)     in /home/ttuser/bxf/bxf-ragged
# Runs 3 models in parallel (c4 mol1, c5 opendde-v2, c6 esmfold2-fast), 21 threads/lane (LAW 1219E).
# Each leg gets a fresh TT_METAL_CACHE so first-sight (28VJ -> 9LV4, same token bucket 576) is genuine.
set -u
B=/home/ttuser/bxf
BASE=$B/bxf-ragged-base
CAND=$B/bxf-ragged
O=$B/artifacts/bxf-ragged/abba1
PY=/home/ttuser/bzg/env/bin/python3
mkdir -p "$O"
: > "$O/chain.log"

export TT_BIO_CACHE=/home/ttuser/bzg/cache
export BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_BIO_OPENDDE_V2=${TT_BIO_OPENDDE_V2:-/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt}
export OMP_NUM_THREADS=21 MKL_NUM_THREADS=21 OPENBLAS_NUM_THREADS=21 NUMEXPR_NUM_THREADS=21

run_model() {
  local chip=$1 model=$2 tag=$3
  (
    export TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip TT_BIO_LEASE_HOLDER=worker:bxf-ragged
    for leg in A1 B1 B2 A2; do
      local tree=$CAND
      [[ $leg == A* ]] && tree=$BASE
      local cache="/tmp/bxf-ragged-abba-cache-c${chip}-${tag}-${leg}"
      rm -rf "$cache"
      mkdir -p "$cache"
      export TT_METAL_CACHE="$cache"
      export PYTHONPATH="$tree"
      echo "$(date -u +%FT%TZ) START c$chip $tag $leg (tree=$tree) load=$(cut -d' ' -f1 /proc/loadavg)" >> "$O/chain.log"
      timeout 1800 "$PY" "$CAND/perf/bxf_ragged/abba_leg.py" \
        --tree "$tree" --model "$model" --data "$B/spd-data" --inputs 28VJ,9LV4 \
        --label "${tag}_${leg}" --out "$O/${tag}_${leg}.json" \
        > "$O/${tag}_${leg}.log" 2>&1
      rc=$?
      rm -rf "$cache"
      echo "$(date -u +%FT%TZ) DONE c$chip $tag $leg rc=$rc" >> "$O/chain.log"
      if [ "$rc" -ne 0 ]; then
        echo "$(date -u +%FT%TZ) ABORT c$chip $tag after $leg rc=$rc" >> "$O/chain.log"
        exit $rc
      fi
    done
  ) &
}

run_model 4 mol1 mol1
run_model 5 opendde-v2 opendde-v2
run_model 6 esmfold2-fast esmfold2-fast

wait
echo "$(date -u +%FT%TZ) ALL_DONE" >> "$O/chain.log"
