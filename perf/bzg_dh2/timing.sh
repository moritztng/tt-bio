#!/bin/bash
# D-H2 price at serving width B=8 on Galaxy .33 (row bzg-dh2-grade).
#
#   CHIP=28 nohup bash perf/bzg_dh2/timing.sh > /home/ttuser/bzg/bzg-dh2-grade/timing.log 2>&1 &
#
# Waits for this row's own grade folds to exit (a timing leg on a loaded box is void), then takes the pod
# guard, the chip lock and the campaign timing lock, and runs four interleaved batch_bench legs
# n0, test, n0, test at B=8 so a slow drift in the box cannot be read as the lever's price.
# AICLK is sampled during the timed rounds by batch_bench itself; a median under 1300 is an artifact.
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-dh2-grade}; T=$ROW/tt-bio
PY=${PY:-/home/ttuser/bzg/env/bin/python}
CHIP=${CHIP:-28}
REP=${REP:-2}
GRUN=${GRUN:-$ROW/run1}                      # the grade whose folds own the box first
TAG=${TAG:-d2}; LEV=${LEV:-+dit_hifi2+dit_cond_hifi2}   # the test arm
OUT=${OUT:-$ROW/timing}; mkdir -p "$OUT"
cd "$T" || exit 1
. perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }
load() { cut -d' ' -f1 /proc/loadavg; }

# 1. the grade owns the box until its folds are gone
for i in $(seq 1 480); do
  n=$(pgrep -cf "spd/bench.py.*$GRUN/" || true)
  [ "${n:-0}" = 0 ] && break
  [ $((i % 10)) = 1 ] && log "grade still folding ($n), waiting"
  sleep 60
done

why=$(foreign) && { log "NOT LAUNCHING: $why"; echo "$why" > "$OUT/STOPPED"; exit 3; }

exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 7200 9 || { log "chip $CHIP busy 2 h, giving up"; exit 4; }
log "chip $CHIP lock held"
exec 8> /tmp/bzg-timing.lock
flock -w ${LOCK_WAIT_S:-10800} 8 || { log "timing lock not granted"; exit 4; }
log "TIMING LOCK taken, load $(load)"

t0=$(date +%s)
while awk -v l="$(load)" 'BEGIN{exit !(l>9.99)}'; do
  [ $(( $(date +%s) - t0 )) -lt ${LOAD_WAIT_S:-3600} ] || { log "load $(load) still loud: leg NOT run"; exit 5; }
  sleep 60
done

RUN=$OUT PAT="bzg_batch/batch_bench.py" EVERY=120 setsid nohup bash perf/bzg_precision/pod_watch.sh \
  >> "$OUT/watch.log" 2>&1 &
WATCH=$!

leg() {  # leg <tag> <levers>
  local tag=$1 lev=$2
  why=$(foreign) && { log "STOP before $tag: $why"; echo "$why" > "$OUT/STOPPED"; return 3; }
  log "leg $tag levers='$lev' load $(load)"
  taskset -c $CHIP,$((CHIP + 32)) env \
    TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-dh2-grade \
    TT_BIO_LEVERS="$lev" TT_METAL_CACHE=$OUT/mcache/c$CHIP \
    TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
    timeout ${TIMEOUT_S:-9000} "$PY" perf/bzg_batch/batch_bench.py --batch 8 --repeat $REP --trace \
      --out "$OUT/$tag.json" >> "$OUT/$tag.log" 2>&1
  log "leg $tag rc=$? load $(load)"
}

leg n0_a ""
leg ${TAG}_a "$LEV"
leg n0_b ""
leg ${TAG}_b "$LEV"

kill $WATCH 2>/dev/null
log "timing done"
