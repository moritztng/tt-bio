#!/bin/bash
# Guarded single-chip headline run on .33: run.sh NAME CHIP [EXTRA_CELL1_ARGS...]
# Checks /home/ttuser/bzg/census/guard.sh before launch and every 5 min; kills job group on foreign use.
set -euo pipefail
R=${BZG_DIR:-/home/ttuser/bzg/bzg-cell1}
G=/home/ttuser/bzg/census/guard.sh
NAME=$1; CHIP=$2; shift 2
L=$R/out/$NAME.log; S=$R/out/$NAME.status; JOUT=$R/out/$NAME.json
mkdir -p "$R/out" "$R/metal-cache" "$R/work"

g=$(bash "$G") || { echo "$(date -u +%FT%TZ) $g" > "$R/ALERT"; echo "refused: $g" > "$S"; exit 3; }

export PATH=/home/ttuser/bzg/env/bin:$PATH
export TT_VISIBLE_DEVICES=$CHIP
export TT_BIO_CACHE=/home/ttuser/bzg/cache
export BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$R/metal-cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

if [ "${NO_RESET:-0}" != "1" ]; then
  echo "reset chip=$CHIP $(date -u +%FT%TZ)" > "$S"
  env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r "$CHIP" >> "$L" 2>&1 || true
fi

cd "$(dirname "$(readlink -f "$0")")/../.."
echo "start $(date -u +%FT%TZ) chip=$CHIP args=$*" >> "$S"
setsid flock -w 600 "/tmp/bzg-chip-$CHIP.lock" \
  timeout 2400 python perf/bzg_cell1/cell1.py \
    --width 8 --warmup 2 --duration-s "${DURATION_S:-300}" --threads 2 \
    --cpu-affinity "${CPU_AFFINITY:-auto}" \
    --timing-lock /tmp/bzg-timing.lock --timing-lock-mode "${TIMING_LOCK_MODE:-sh}" \
    --work-dir "$R/work/$NAME" --out "$JOUT" "$@" >> "$L" 2>&1 < /dev/null &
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
    sleep 20
    kill -9 -"$J" 2>/dev/null || true
    echo "killed-foreign $(date -u +%FT%TZ)" >> "$S"
    exit 4
  }
done
set +e
wait "$J"
rc=$?
echo "rc=$rc end $(date -u +%FT%TZ)" >> "$S"
exit "$rc"
