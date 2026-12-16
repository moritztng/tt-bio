#!/bin/bash
# One chip leg of bzg-batch-grade on Galaxy .33: pod guard, chip lock, reset if needed, then the python command.
# Charter state/bzg/CHARTER.md: no chip work while anyone outside the campaign is on the box, and the reset
# and the folds hold `flock /tmp/bzg-chip-<n>.lock` so no sibling leg can reset a chip mid-fold.
#
#   ROW=/home/ttuser/bzg/bzg-batch-grade CHIP=24 bash perf/bzg_batch/chip_run.sh perf/bzg_firstblock/grade_fb.py --arm b1 ...
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-firstblock-grade}
TREE=${TREE:-$ROW/tree-fix}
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
export TT_BIO_LEASE_HOLDER=worker:bzg-firstblock-grade CHIP ROW
echo "$(date -u +%FT%TZ) chip $CHIP: $*"

# The chip lock is held across the reset AND the folds (fd 9 survives the exec below), so no sibling leg can
# reset a chip this one is folding on, and resets are serialised box-wide: eight concurrent `tt-smi -r` on .33
# left every chip they touched reading 0xffffffff (2026-12-16 14:34Z). Whether the reset worked is answered by
# the fold opening the chip, NOT by `tt-smi -ls`: enumeration walks the whole cluster and fails on ANY dirty
# chip on the box, including other rows' chips this row must not reset. The caller retries the whole leg.
exec 9> "/tmp/bzg-chip-$CHIP.lock"
flock -x 9
# A Galaxy chip's ARC needs ~30 s after `tt-smi -r` before it is back: opening it 5 s later reads heartbeat
# 0xffffffff and tt-bio refuses the chip as dead (2026-12-16, seven chips "dead" that a reset plus 30 s
# revived). Wait for the heartbeat, not for a fixed sleep. On .33 the UMD index is the /dev node + 8.
NODE=${NODE:-$((CHIP - 8))}
hb() { cat "/sys/class/tenstorrent/tenstorrent!$NODE/tt_heartbeat" 2>/dev/null; }
# AND reset ONLY a chip that needs it: a reset takes the ARC down for ~30-60 s, so resetting a live chip
# before every launch is what left all eight of this row's chips dead at 14:34Z and again at 14:56Z.
# A live ARC is necessary but not sufficient: a chip whose RISC firmware never launched reads a climbing
# heartbeat and still throws "Device init: failed to initialize FW! Try resetting the board" on open_device
# (chip 29, 2026-12-16 15:13Z). So a leg that does not exit 0 arms DIRTY, and the next leg on that chip resets
# before it runs, whatever the heartbeat says. A clean exit disarms it.
DIRTY=$ROW/dirty_c$CHIP
need=0
[ "$(hb)" = 4294967295 ] && need=1
[ -f "$DIRTY" ] && need=1
for i in 1 2 3; do
  [ $need = 1 ] || break
  flock -x /tmp/bzg-reset.lock -c "timeout 300 tt-smi -r $CHIP >> $ROW/reset_c$CHIP.log 2>&1"
  rm -f "$DIRTY"
  for _ in $(seq 1 12); do sleep 5; [ "$(hb)" != 4294967295 ] && break; done
  [ "$(hb)" != 4294967295 ] && break
  echo "$(date -u +%FT%TZ) chip $CHIP: ARC still dead after reset $i" | tee -a "$ROW/reset_c$CHIP.log"
done

# Two cores per chip process (the campaign's launch recipe): uncapped host threads read 16.3-16.9 s against
# 9.73 s quiet and took loadavg to 140 (bzg-orchestrator 2026-12-16).
date -u +%FT%TZ > "$DIRTY"
taskset -c "$CHIP,$((CHIP + 32))" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$PY" "$@"
rc=$?
[ $rc -eq 0 ] && rm -f "$DIRTY"   # a leg that died may have left the chip dirty; the next leg resets it
exit $rc
