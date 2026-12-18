#!/usr/bin/env bash
# bxf-ddev2: wait for a chip to fall idle, then run the stage/sub-op census on it.
# Usage: subprof_queued.sh <chip> <tag> [extra subprof.py flags...]
set -u
CHIP=$1 TAG=$2; shift 2
WT=/home/ttuser/bxf/ddev2-ditact
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/subprof/$TAG
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=/home/ttuser/bxf/bxf-ddev2-xn8/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$WT" || exit 1
for _ in $(seq 1 540); do
  pgrep -f "[b]ench.py .*--chip $CHIP " > /dev/null || break
  sleep 10
done
LOG="$OUT/run.log"
echo "=== START $(date -u +%FT%TZ) chip=$CHIP tag=$TAG args=$* load=$(cut -d' ' -f1-3 /proc/loadavg) ===" >> "$LOG"
timeout 10800 "$PY" perf/bxf_ddev2/subprof.py --out "$OUT" "$@" >> "$LOG" 2>&1
rc=$?
echo "=== END $(date -u +%FT%TZ) chip=$CHIP tag=$TAG rc=$rc ===" >> "$LOG"
