#!/bin/bash
# One TRACED lever A/B at the fair cfcb_512 cell on Galaxy .33 (row bzg-dit-fuse).
#
#   CHIP=16 SPEC=dit_gres,dit_shard,dit_fc123g REP=4 nohup bash perf/bzg_dit_fuse/ab.sh > out/<tag>.log 2>&1 &
#
# Campaign rules this enforces so a caller cannot get them wrong (state/bzg/CHARTER.md, TIMING-QUEUE.md):
#   - pod guard before the launch, and a standalone pod_watch every 2 min during it;
#   - the campaign timing lock, one seconds-per-fold leg at a time on the whole box;
#   - the chip's own lock, held across the whole leg through an fd that survives the exec;
#   - single-digit loadavg at the take, polled up to LOAD_WAIT_S (a leg run on a loaded box is void);
#   - taskset k,k+32 and OMP 2, the capped recipe every BZG per-chip process uses.
# AICLK is sampled during each fold by xmodel_ab.py itself; a fold median under 1300 MHz is an artifact and the
# report says so rather than calling it a regression.
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-dit-fuse}; T=$ROW/tt-bio
PY=${PY:-/home/ttuser/bzg/env/bin/python}
CHIP=${CHIP:?CHIP=<chip>}; SPEC=${SPEC:?SPEC=<comma lever list>}
REP=${REP:-4}; TARGET=${TARGET:-cfcb}; SIZE=${SIZE:-512}
TAG=${TAG:-tr_$(echo "$SPEC" | tr ',' '_')}
LOAD_MAX=${LOAD_MAX:-9.99}; LOAD_WAIT_S=${LOAD_WAIT_S:-2400}; LOCK_WAIT_S=${LOCK_WAIT_S:-10800}
OUT=$ROW/out/$TAG; mkdir -p "$OUT"
cd "$T" || exit 1
. perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }
load() { cut -d' ' -f1 /proc/loadavg; }

why=$(foreign) && { log "NOT LAUNCHING: $why"; echo "$why" > "$OUT/STOPPED"; exit 3; }

exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 7200 9 || { log "chip $CHIP busy 2 h, giving up"; exit 4; }
log "chip $CHIP lock held"
exec 8> /tmp/bzg-timing.lock
flock -w $LOCK_WAIT_S 8 || { log "timing lock not granted in ${LOCK_WAIT_S}s"; exit 4; }
log "TIMING LOCK taken, load $(load)"

# The box must be quiet for a seconds-per-fold leg. Poll rather than void the leg outright: on this box the
# loud rows are sibling grades that end, and the timing lock is held while we wait, so nobody else starts one.
t0=$(date +%s)
while awk -v l="$(load)" -v m="$LOAD_MAX" 'BEGIN{exit !(l>m)}'; do
  [ $(( $(date +%s) - t0 )) -lt $LOAD_WAIT_S ] || { log "load $(load) still above $LOAD_MAX after ${LOAD_WAIT_S}s: leg NOT run"; exit 5; }
  sleep 60
done
why=$(foreign) && { log "STOP before launch: $why"; echo "$why" > "$OUT/STOPPED"; exit 3; }
LOAD_START=$(load); log "load $LOAD_START, launching $TAG spec=$SPEC chip=$CHIP rep=$REP target=${TARGET}_$SIZE"

PAT="perf/of3_4xpd/xmodel_ab.py.*--label $TAG"
RUN=$OUT PAT=$PAT EVERY=120 setsid nohup bash perf/bzg_precision/pod_watch.sh >> "$OUT/watch.log" 2>&1 &
WATCH=$!
( while kill -0 $WATCH 2>/dev/null; do echo "$(date -u +%FT%TZ) load $(load)"; sleep 60; done ) >> "$OUT/load.log" 2>&1 &
LOADLOG=$!

taskset -c $CHIP,$((CHIP + 32)) env \
  TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-dit-fuse \
  TT_METAL_CACHE=$ROW/mcache/c$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
  timeout ${TIMEOUT_S:-9000} "$PY" perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --tree "$T" --size $SIZE --target $TARGET --trace \
    --ab-lever "$SPEC" --repeat $REP --label "$TAG" --out "$OUT/ab.json" >> "$OUT/ab.log" 2>&1
rc=$?
kill $WATCH $LOADLOG 2>/dev/null
log "$TAG rc=$rc load_start=$LOAD_START load_end=$(load)"
exit $rc
