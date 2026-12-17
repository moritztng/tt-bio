#!/bin/bash
# Guarded python harness on one .33 chip (run_burn.sh with the script as an argument): run_py.sh NAME CHIP SCRIPT [ARGS...]
set -u
P=${BZG_DIR:-/home/ttuser/bzg/bzg-power}
G=/home/ttuser/bzg/census/guard.sh
NAME=$1; CHIP=$2; PY=$3; shift 3
L=$P/out/$NAME.log; S=$P/out/$NAME.status
g=$(bash "$G") || { echo "refused: $g" > "$S"; exit 3; }
export PATH=/home/ttuser/bzg/env/bin:$PATH TT_VISIBLE_DEVICES=$CHIP
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache TT_METAL_CACHE=$P/metal-cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
echo "reset chip=$CHIP $(date -u +%FT%TZ)" > "$S"
env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r "$CHIP" >> "$L" 2>&1 || true
cd $P/tt-bio
echo "start $(date -u +%FT%TZ) chip=$CHIP args=$*" >> "$S"
setsid flock -w 600 "/tmp/bzg-chip-$CHIP.lock" taskset -c "$CHIP,$((CHIP + 32))" \
  timeout 2400 python "$PY" --out "$P/out/$NAME.json" "$@" >> "$L" 2>&1 < /dev/null &
J=$!; echo "pid $J" >> "$S"
while kill -0 "$J" 2>/dev/null; do
  for _ in $(seq 60); do sleep 5; kill -0 "$J" 2>/dev/null || break; done
  kill -0 "$J" 2>/dev/null || break
  g=$(bash "$G") || { kill -INT -"$J"; sleep 20; kill -9 -"$J"; echo "killed-foreign $(date -u +%FT%TZ) $g" >> "$S"; exit 4; }
done
wait "$J"; echo "rc=$? end $(date -u +%FT%TZ)" >> "$S"
