#!/bin/bash
# Guarded launcher for bzg-census-main61 on .33 chips 11,16,17,18,19,28,29.
# Usage: leg.sh NAME CHIP [--timing-lock] SCRIPT [ARGS...]
# Checks /home/ttuser/bzg/census/guard.sh before launch and every 5 min while running.
set -euo pipefail
R=/home/ttuser/bzg/bzg-census-main61
G=/home/ttuser/bzg/census/guard.sh
NAME=$1
CHIP=$2
shift 2
case " 11 16 17 18 19 28 29 " in
  *" $CHIP "*) ;;
  *) echo "refused: chip $CHIP not in booked {11,16,17,18,19,28,29}"; exit 2 ;;
esac
TIMING=0
if [[ ${1:-} == --timing-lock ]]; then
  TIMING=1
  shift
fi
SCRIPT=$1
shift
L=$R/out/$NAME.log
S=$R/out/$NAME.status
mkdir -p "$R/out" "$R/mcache/c$CHIP" "$R/tmp/c$CHIP"
g=$(bash "$G") || { echo "$g" > "$R/ALERT"; echo "refused: $g" > "$S"; exit 3; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-census-main61
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$R/mcache/c$CHIP TMPDIR=$R/tmp/c$CHIP
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2
export PATH=/home/ttuser/bzg/env/bin:$PATH
cd "$R/tt-bio"
export PYTHONPATH=$PWD
echo "start $(date -u +%FT%TZ) chip=$CHIP timing=$TIMING script=$SCRIPT args=$*" > "$S"
exec 9>"/tmp/bzg-chip-$CHIP.lock"
flock -n 9 || { echo "chip-$CHIP-busy" >> "$S"; exit 4; }
if [[ $TIMING == 1 ]]; then
  exec 8>"/tmp/bzg-timing.lock"
  flock 8
  echo "timing-lock taken $(date -u +%FT%TZ) load=$(cat /proc/loadavg)" >> "$S"
fi
setsid taskset -c "$CHIP,$((CHIP + 32))" timeout 3600 python3 -u "$SCRIPT" "$@" > "$L" 2>&1 < /dev/null &
J=$!
echo "pid $J" >> "$S"
while kill -0 "$J" 2>/dev/null; do
  for _ in $(seq 60); do sleep 5; kill -0 "$J" 2>/dev/null || break; done
  kill -0 "$J" 2>/dev/null || break
  g=$(bash "$G") || {
    echo "$(date -u +%FT%TZ) $g" >> "$R/ALERT"
    kill -TERM -- "-$J" 2>/dev/null || true
    sleep 15
    kill -9 -- "-$J" 2>/dev/null || true
    echo "killed-foreign $(date -u +%FT%TZ)" >> "$S"
    exit 4
  }
done
rc=0
wait "$J" || rc=$?
echo "rc=$rc end $(date -u +%FT%TZ)" >> "$S"
exit "$rc"
