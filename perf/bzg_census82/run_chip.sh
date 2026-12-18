#!/bin/bash
# Guarded runner for bzg-census82 on .33. Verifies guard.sh AND 160 W TDP before launch; does NOT tt-smi -r by default.
# Usage: run_chip.sh NAME CHIP SCRIPT [ARGS...]
set -u
P=${BZG_DIR:-/home/ttuser/bzg/bzg-census82}
G=/home/ttuser/bzg/census/guard.sh
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
NAME=$1; CHIP=$2; PY=$3; shift 3
mkdir -p "$P/out" "$P/metal-cache" "$P/work"
L=$P/out/$NAME.log; S=$P/out/$NAME.status

g=$(bash "$G") || { echo "refused: $g" > "$S"; exit 3; }

# Map UMD chip index to /dev/tenstorrent node (0-15 -> 0-15, 16-23 -> 24-31, 24-27 -> 16-19, 28-31 -> 20-23)
node=$CHIP
if [ "$CHIP" -ge 16 ] && [ "$CHIP" -le 23 ]; then node=$((CHIP + 8))
elif [ "$CHIP" -ge 24 ] && [ "$CHIP" -le 27 ]; then node=$((CHIP - 8))
elif [ "$CHIP" -ge 28 ] && [ "$CHIP" -le 31 ]; then node=$((CHIP - 8))
fi

tdp_str=$($TDP "$node" get 2>&1 || true)
echo "pre-check chip=$CHIP node=$node tdp=($tdp_str) $(date -u +%FT%TZ)" > "$S"
if [ "${ALLOW_130W:-0}" != "1" ] && ! echo "$tdp_str" | grep -q "160 W"; then
  echo "tdp not 160 W, waiting 25s for keep160..." >> "$S"
  sleep 25
  tdp_str=$($TDP "$node" get 2>&1 || true)
  echo "re-check tdp=($tdp_str) $(date -u +%FT%TZ)" >> "$S"
  if ! echo "$tdp_str" | grep -q "160 W"; then
    echo "ABORT: tdp is not 160 W" >> "$S"
    exit 5
  fi
fi

export PATH=/home/ttuser/bzg/env/bin:$PATH
export TT_VISIBLE_DEVICES=$CHIP
export TT_BIO_CACHE=/home/ttuser/bzg/cache
export BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$P/metal-cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

cd "$P/tt-bio"
echo "start $(date -u +%FT%TZ) chip=$CHIP py=$PY args=$*" >> "$S"
setsid flock -w 600 "/tmp/bzg-chip-$CHIP.lock" taskset -c "$CHIP,$((CHIP + 32))" \
  timeout 2400 python -u "$PY" "$@" >> "$L" 2>&1 < /dev/null &
J=$!; echo "pid $J" >> "$S"
while kill -0 "$J" 2>/dev/null; do
  for _ in $(seq 60); do sleep 5; kill -0 "$J" 2>/dev/null || break; done
  kill -0 "$J" 2>/dev/null || break
  g=$(bash "$G") || { kill -INT -"$J" 2>/dev/null; sleep 20; kill -9 -"$J" 2>/dev/null; echo "killed-foreign $(date -u +%FT%TZ) $g" >> "$S"; exit 4; }
done
wait "$J"; rc=$?
echo "rc=$rc end $(date -u +%FT%TZ)" >> "$S"
exit "$rc"
