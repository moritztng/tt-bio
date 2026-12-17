#!/bin/bash
# Guarded launcher for bzg-b16 probes and timing runs on Equinix .33.
# Usage: run_chip.sh NAME CHIP CMD [ARGS...]
set -euo pipefail
R=/home/ttuser/bzg/bzg-b16
G=/home/ttuser/bzg/census/guard.sh
NAME=$1
CHIP=$2
shift 2
L=$R/out/$NAME.log
S=$R/out/$NAME.status
mkdir -p "$R/out" "$R/mcache" "$R/tmp"

g=$(bash "$G") || { echo "$(date -u +%FT%TZ) $g" >> "$R/ALERT"; echo "refused: $g" > "$S"; exit 3; }

export TT_VISIBLE_DEVICES=$CHIP
export TT_BIO_CACHE=/home/ttuser/bzg/cache
export BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TT_METAL_CACHE=$R/mcache/c$CHIP
export PYTHONPATH=$R/tt-bio
export PATH=/home/ttuser/bzg/env/bin:$PATH
mkdir -p "$TT_METAL_CACHE"

cd "$R/tt-bio"
echo "start $(date -u +%FT%TZ) chip=$CHIP cmd=$*" > "$S"
setsid flock "/tmp/bzg-chip-$CHIP.lock" taskset -c "$CHIP,$((CHIP + 32))" timeout --foreground "${BZG_TIMEOUT:-7200}" "$@" > "$L" 2>&1 < /dev/null &
J=$!
echo "pid $J" >> "$S"
while kill -0 "$J" 2>/dev/null; do
  for _ in $(seq 60); do
    sleep 5
    kill -0 "$J" 2>/dev/null || break
  done
  kill -0 "$J" 2>/dev/null || break
  g=$(bash "$G") || {
    echo "$(date -u +%FT%TZ) $g" >> "$R/ALERT"
    kill -INT -"$J" 2>/dev/null || true
    sleep 15
    kill -9 -"$J" 2>/dev/null || true
    echo "killed-foreign $(date -u +%FT%TZ)" >> "$S"
    exit 4
  }
done
set +e
wait "$J"
RC=$?
echo "rc=$RC end $(date -u +%FT%TZ)" >> "$S"
exit "$RC"
