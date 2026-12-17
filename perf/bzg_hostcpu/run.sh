#!/bin/bash
# Guarded leg on .33: run.sh NAME CHIP SCRIPT [ARGS...]   (SCRIPT relative to the tree, e.g. perf/bzg_hostcpu/attrib.py)
# Census guard before launch and every 5 min; on foreign use the job group is stopped and ALERT written.
# Launch detached: setsid nohup bash perf/bzg_hostcpu/run.sh ... >/dev/null 2>&1 &
set -euo pipefail
R=${BZG_DIR:-/home/ttuser/bzg/bzg-hostcpu}
G=/home/ttuser/bzg/census/guard.sh
NAME=$1; CHIP=$2; SCRIPT=$3; shift 3
L=$R/out/$NAME.log; S=$R/out/$NAME.status
mkdir -p "$R/out" "${METAL_CACHE:-$R/metal-cache}" "$R/work"
g=$(bash "$G") || { echo "$(date -u +%FT%TZ) $g" > "$R/ALERT"; echo "refused: $g" > "$S"; exit 3; }

export PATH=/home/ttuser/bzg/env/bin:$PATH
export TT_VISIBLE_DEVICES=$CHIP
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=${METAL_CACHE:-$R/metal-cache}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

cd "$(dirname "$(readlink -f "$0")")/../.."
echo "start $(date -u +%FT%TZ) chip=$CHIP $SCRIPT $*" > "$S"
setsid flock -w 600 "/tmp/bzg-chip-$CHIP.lock" taskset -c "$CHIP,$((CHIP + 32))" \
  timeout "${TIMEOUT_S:-3600}" python "$SCRIPT" --work-dir "$R/work/$NAME" "$@" >> "$L" 2>&1 < /dev/null &
J=$!
echo "pid $J" >> "$S"
while kill -0 "$J" 2>/dev/null; do
  for _ in $(seq 60); do sleep 5; kill -0 "$J" 2>/dev/null || break; done
  kill -0 "$J" 2>/dev/null || break
  g=$(bash "$G") || {
    echo "$(date -u +%FT%TZ) $g" >> "$R/ALERT"
    kill -INT -"$J" 2>/dev/null || true; sleep 20; kill -9 -"$J" 2>/dev/null || true
    echo "killed-foreign $(date -u +%FT%TZ)" >> "$S"; exit 4
  }
done
set +e; wait "$J"; rc=$?
echo "rc=$rc end $(date -u +%FT%TZ)" >> "$S"
exit "$rc"
