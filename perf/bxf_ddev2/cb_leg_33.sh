#!/usr/bin/env bash
# bxf-ddev2: one leg at an ARBITRARY lever string, to bisect which group puts the static circular
# buffer region over the L1 buffers at chunk width 5.
#
# Known: the candidate WS set folds 44/44 at --samples 5; the full pass-2 stack (WS + triatt_lofi +
# APB + DIT) clashes 44/44. The extra levers are the three groups below, so each leg here turns one
# group on at a time at the shipped chunk width and the cold fold decides it: the clash is raised at
# program compile inside the first denoise step.
#
# Usage: cb_leg_33.sh <chip> <group-name> <lever-string> [samples] [mps|def]
set -u
CHIP=$1 NAME=$2 LEV=$3 W=${4:-5} MPS=${5:-def}
WT=/home/ttuser/bxf/ddev2-mps
CACHE_TREE=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/cb33
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$CACHE_TREE/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$WT" || exit 1

TAG="cb_${NAME}_w${W}_mps${MPS}_c${CHIP}"
LOG="$OUT/${TAG}.log"
for _ in $(seq 1 720); do
  pgrep -f "[b]ench.py .*--chip $CHIP " > /dev/null || break
  sleep 10
done
echo "=== START $(date -u +%FT%TZ) chip=$CHIP group=$NAME w=$W mps=$MPS ===" >> "$LOG"
echo "levers: $LEV" >> "$LOG"
if [ "$MPS" = "def" ]; then
  timeout 7200 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/$TAG" --chip "$CHIP" \
      --arm "${NAME}:fast:L=${LEV}" --inputs 9TH6_512 --seed 101 --warm 1 --samples "$W" \
      --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
else
  timeout 7200 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/$TAG" --chip "$CHIP" \
      --arm "${NAME}:fast:L=${LEV}" --inputs 9TH6_512 --seed 101 --warm 1 --samples "$W" \
      --max-parallel-samples "$MPS" --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
fi
rc=$?   # before any command substitution
echo "=== END $(date -u +%FT%TZ) chip=$CHIP group=$NAME w=$W mps=$MPS rc=$rc ===" >> "$LOG"
