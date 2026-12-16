#!/bin/bash
# One chip leg of bzg-batch-grade on Galaxy .33: pod guard, chip lock, reset, then the python command.
# Charter state/bzg/CHARTER.md: no chip work while anyone outside the campaign is on the box, and the reset
# and the folds hold `flock /tmp/bzg-chip-<n>.lock` so no sibling leg can reset a chip mid-fold.
#
#   ROW=/home/ttuser/bzg/bzg-batch-grade CHIP=24 bash perf/bzg_batch/chip_run.sh perf/bzg_batch/grade_batch.py --arm b1 ...
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-batch-grade}
TREE=${TREE:-$ROW/tt-bio}
PY=${PY:-/home/ttuser/bzg/env/bin/python}
CHIP=${CHIP:?CHIP=<umd index>}
SEED_CACHE=${SEED_CACHE:-/home/ttuser/bzg/census/metal-cache}
. "$(cd "$(dirname "$0")" && pwd)/../bzg_precision/pod_lib.sh"
CLAIM_N0=${CLAIM_N0:-$(wc -l < $CLAIM)}

why=$(foreign) && { echo "$(date -u +%FT%TZ) NOT LAUNCHING: $why"; exit 3; }
mkdir -p "$ROW/mcache"
[ -d "$ROW/mcache/c$CHIP" ] || cp -a "$SEED_CACHE" "$ROW/mcache/c$CHIP" 2>/dev/null || mkdir -p "$ROW/mcache/c$CHIP"
cd "$TREE" || exit 1

export PATH=/home/ttuser/bzg/env/bin:$PATH
export PYTHONPATH=$TREE TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$ROW/mcache/c$CHIP TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP
export TT_BIO_LEASE_HOLDER=worker:bzg-batch-grade CHIP ROW
echo "$(date -u +%FT%TZ) chip $CHIP: reset then $*"
# A chip left dirty by an earlier process fails the first reset's re-init ("Read 0xffffffff over PCIe ID N")
# and clears on a second one, so reset until `tt-smi -ls` sees the board again (3 tries, 2026-12-16 on chip 24).
exec flock "/tmp/bzg-chip-$CHIP.lock" bash -c '
  for i in 1 2 3; do
    timeout 300 tt-smi -r "$CHIP" >> "$ROW/reset_c$CHIP.log" 2>&1
    timeout 180 tt-smi -ls > /dev/null 2>&1 && break
    echo "$(date -u +%FT%TZ) chip $CHIP: reset attempt $i did not clear it" >> "$ROW/reset_c$CHIP.log"
    sleep 10
  done
  exec "$@"' _ "$PY" "$@"
