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
exec flock "/tmp/bzg-chip-$CHIP.lock" bash -c \
  'timeout 300 tt-smi -r "$CHIP" >> "$ROW/reset_c$CHIP.log" 2>&1; exec "$@"' _ "$PY" "$@"
