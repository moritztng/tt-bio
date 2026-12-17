#!/bin/bash
# Guarded leg for bzg-kl-sdpa2: leg.sh NAME CHIP CORES SCRIPT ARGS...
# Guard before launch and every 5 min, chip flock, OMP=2, taskset.
R=/home/ttuser/bzg/bzg-kl-sdpa2
G=/home/ttuser/bzg/census/guard.sh
NAME=$1; CHIP=$2; CORES=$3; SCRIPT=$4; shift 4
mkdir -p "$R/out"
L="$R/out/$NAME.log"
S="$R/out/$NAME.status"
g=$(bash "$G") || { echo "$g" > "$R/ALERT"; echo "refused: $g" > "$S"; exit 3; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
export TT_METAL_CACHE="$R/metal-cache-c$CHIP" PATH="/home/ttuser/bzg/env/bin:$PATH"
cd "$R/tt-bio"
echo "start $(date -u +%FT%TZ) chip=$CHIP cores=$CORES script=$SCRIPT args=$* git=$(git rev-parse --short HEAD)" > "$S"
[ -n "${TLOCK:-}" ] && PRE="flock /tmp/bzg-timing.lock" || PRE=""
setsid flock "/tmp/bzg-chip-$CHIP.lock" $PRE taskset -c "$CORES" timeout 3600 python3 "$SCRIPT" "$@" > "$L" 2>&1 < /dev/null &
J=$!
echo "pid $J" >> "$S"
while kill -0 "$J" 2>/dev/null; do
  for i in $(seq 60); do sleep 5; kill -0 "$J" 2>/dev/null || break; done
  kill -0 "$J" 2>/dev/null || break
  g=$(bash "$G") || {
    echo "$(date -u +%FT%TZ) $g" >> "$R/ALERT"
    kill -INT -"$J"
    sleep 20
    kill -9 -"$J" 2>/dev/null
    echo "killed-foreign $(date -u +%FT%TZ)" >> "$S"
    exit 4
  }
done
wait "$J"
echo "rc=$? end $(date -u +%FT%TZ)" >> "$S"
