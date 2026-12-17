#!/bin/bash
# Guarded launcher for bzg-kl-pairswig on .33 chips 17, 28, 29.
# Usage: leg.sh NAME CHIP [--timing-lock] SCRIPT [ARGS...]
# Refuses to start unless /home/ttuser/bzg/census/guard.sh is CLEAN, and re-checks every 5 min
# while the job runs: a foreign user on .33 stops our chip work within 60 s (state/bzg/CHARTER.md).
set -euo pipefail
R=/home/ttuser/bzg/bzg-kl-pairswig
G=/home/ttuser/bzg/census/guard.sh
NAME=$1
CHIP=$2
shift 2
case " 17 28 29 " in
  *" $CHIP "*) ;;
  *) echo "refused: chip $CHIP not in booked {17,28,29}"; exit 2 ;;
esac
TIMING=0
if [[ ${1:-} == --timing-lock ]]; then TIMING=1; shift; fi
SCRIPT=$1
shift
L=$R/out/$NAME.log
S=$R/out/$NAME.status
mkdir -p "$R/out" "$R/mcache/c$CHIP" "$R/tmp/c$CHIP"
g=$(bash "$G") || { echo "$g" > "$R/ALERT"; echo "refused: $g" > "$S"; exit 3; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-kl-pairswig
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$R/mcache/c$CHIP TMPDIR=$R/tmp/c$CHIP
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2
export PATH=/home/ttuser/bzg/env/bin:$PATH
cd "$R/wt"
export PYTHONPATH=$PWD
echo "start $(date -u +%FT%TZ) chip=$CHIP timing=$TIMING script=$SCRIPT args=$*" > "$S"
exec 9>"/tmp/bzg-chip-$CHIP.lock"
flock -n 9 || { echo "chip-$CHIP-busy" >> "$S"; exit 4; }
if [[ $TIMING == 1 ]]; then
  exec 8>"/tmp/bzg-timing.lock"
  flock 8
  echo "timing-lock taken $(date -u +%FT%TZ) load=$(cat /proc/loadavg)" >> "$S"
fi
# The watcher must NOT inherit the chip (9) or timing (8) lock fds. It outlives nothing, but its own
# `sleep` child does: a killed watcher leaves an orphaned `sleep` holding the flock, and the chip then
# reads busy for up to 5 min while nothing runs on it, which is the trap CHARTER.md names.
( while sleep 300; do
    if ! g=$(bash "$G"); then
      echo "$g" > "$R/ALERT"
      echo "guard tripped $(date -u +%FT%TZ): $g" >> "$S"
      pkill -P $$ -f "$SCRIPT" || true
      exit 0
    fi
  done ) 9>&- 8>&- &
WATCH=$!
set +e
python3 "$SCRIPT" "$@" >> "$L" 2>&1
rc=$?
set -e
kill -- -$WATCH 2>/dev/null || kill $WATCH 2>/dev/null || true
pkill -P $WATCH 2>/dev/null || true
echo "end $(date -u +%FT%TZ) rc=$rc" >> "$S"
exit $rc
