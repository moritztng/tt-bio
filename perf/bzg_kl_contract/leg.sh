#!/bin/bash
# Guarded leg for bzg-kl-contract on .33 (chips 4,5,6,7 only).
# Usage: perf/bzg_kl_contract/leg.sh NAME CHIP SCRIPT [ARGS...]
set -euo pipefail
R=/home/ttuser/bzg/bzg-kl-contract
G=/home/ttuser/bzg/census/guard.sh
NAME=$1
CHIP=$2
SCRIPT=$3
shift 3
[[ $CHIP =~ ^[4567]$ ]] || { echo "refused: chip $CHIP not in {4,5,6,7}"; exit 2; }
L=$R/out/$NAME.log
S=$R/out/$NAME.status
mkdir -p "$R/out" "$R/mcache/c$CHIP" "$R/tmp/c$CHIP"
g=$(bash "$G") || { echo "$g" > "$R/ALERT"; echo "refused: $g" > "$S"; exit 3; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-kl-contract
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$R/mcache/c$CHIP TMPDIR=$R/tmp/c$CHIP
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2
export PATH=/home/ttuser/bzg/env/bin:$PATH
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
export PYTHONPATH=$ROOT
cd "$ROOT"
echo "start $(date -u +%FT%TZ) chip=$CHIP script=$SCRIPT args=$*" > "$S"
setsid flock "/tmp/bzg-chip-$CHIP.lock" taskset -c "$CHIP,$((CHIP + 32))" \
  timeout 3600 /home/ttuser/bzg/env/bin/python -u "perf/bzg_kl_contract/$SCRIPT" "$@" \
  > "$L" 2>&1 < /dev/null &
J=$!
echo "pid $J" >> "$S"
while kill -0 "$J" 2>/dev/null; do
  for _ in $(seq 60); do sleep 5; kill -0 "$J" 2>/dev/null || break; done
  kill -0 "$J" 2>/dev/null || break
  g=$(bash "$G") || {
    echo "$(date -u +%FT%TZ) $g" >> "$R/ALERT"
    kill -INT -- "-$J" 2>/dev/null || true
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
