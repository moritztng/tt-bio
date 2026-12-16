#!/bin/bash
# This row's whole chip plan, in the order the box allows: the FAIR-cell timing leg alone on a quiet host
# under the campaign timing lock, then the eight-chip paired grade. One detached process owns both, so no
# turn has to wait for either.
#
#   ROW=/home/ttuser/bzg/bzg-batch-grade nohup setsid bash perf/bzg_batch/chain.sh > $ROW/chain.log 2>&1 &
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-batch-grade}
TREE=${TREE:-$ROW/tt-bio}
TCHIP=${TCHIP:-29}
RUN=${RUN:-$ROW/run1}
HERE=$(cd "$(dirname "$0")" && pwd)
log() { echo "$(date -u +%FT%TZ) $*"; }

if [ ! -s "$ROW/out/fairtime_c$TCHIP.json" ]; then
  log "waiting for /tmp/bzg-timing.lock (load $(cut -d' ' -f1 /proc/loadavg))"
  flock -w 7200 -x /tmp/bzg-timing.lock bash -c '
    echo "$(date -u +%FT%TZ) timing lock held, load=$(cut -d" " -f1 /proc/loadavg)"
    for try in 1 2 3; do
      ROW="'"$ROW"'" TREE="'"$TREE"'" CHIP="'"$TCHIP"'" timeout 5400 bash "'"$HERE"'/chip_run.sh" \
        perf/bzg_batch/batch_bench.py --batch 1,4,8 --repeat 3 --trace \
        --fixture perf/size512/fixtures/cfcb_512.yaml --out "'"$ROW"'/out/fairtime_c'"$TCHIP"'.json" \
        >> "'"$ROW"'/fairtime_c'"$TCHIP"'.log.$try" 2>&1 && break
      echo "$(date -u +%FT%TZ) timing leg attempt $try failed"
      sleep 30
    done'
  log "timing leg done rc=$? ($(ls -s "$ROW/out/fairtime_c$TCHIP.json" 2>/dev/null || echo "no json"))"
else
  log "timing leg already has $ROW/out/fairtime_c$TCHIP.json, skipping"
fi

log "grade fan-out starts"
ROW=$ROW TREE=$TREE RUN=$RUN bash "$HERE/grade_run.sh"
log "chain done"
