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

# The chip lock is held across the reset AND the folds (fd 9 survives the exec below), so no sibling leg can
# reset a chip this one is folding on. Resets themselves are serialised box-wide: eight concurrent `tt-smi -r`
# on .33 left every one of this row's chips reading 0xffffffff (2026-12-16 14:34Z), and a chip left dirty by
# an earlier process needs a second reset anyway, so retry until the board re-initialises.
exec 9> "/tmp/bzg-chip-$CHIP.lock"
flock -x 9
for i in 1 2 3 4; do
  flock -x /tmp/bzg-reset.lock -c \
    "timeout 300 tt-smi -r $CHIP >> $ROW/reset_c$CHIP.log 2>&1; sleep 5; timeout 240 tt-smi -ls > /dev/null 2>&1" \
    && break
  echo "$(date -u +%FT%TZ) chip $CHIP: reset attempt $i did not clear the board" | tee -a "$ROW/reset_c$CHIP.log"
  sleep $((15 * i))
done
# Two cores per chip process (the campaign's launch recipe): uncapped host threads read 16.3-16.9 s against
# 9.73 s quiet and took loadavg to 140 (bzg-orchestrator 2026-12-16).
exec taskset -c "$CHIP,$((CHIP + 32))" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$PY" "$@"
