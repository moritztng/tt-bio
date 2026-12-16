#!/bin/bash
# This row's whole chip plan in one detached process, so no turn has to wait for any of it:
#   1. the FAIR-cell timing leg, alone on the box under the campaign timing lock (a short wait: the box must
#      not sit idle for an hour behind somebody else's queue),
#   2. the eight-chip paired grade, which tolerates a shared host,
#   3. the timing leg again with a long wait, if step 1 never got the lock.
#
#   ROW=/home/ttuser/bzg/bzg-batch-grade nohup setsid bash perf/bzg_batch/chain.sh > $ROW/chain.log 2>&1 &
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-batch-grade}
TREE=${TREE:-$ROW/tt-bio}
TCHIP=${TCHIP:-29}
RUN=${RUN:-$ROW/run1}
HERE=$(cd "$(dirname "$0")" && pwd)
JSON=$ROW/out/fairtime_c$TCHIP.json
log() { echo "$(date -u +%FT%TZ) $*"; }

timing() {   # $1 = seconds to wait for the campaign timing lock
  [ -s "$JSON" ] && { log "timing leg already has $JSON"; return 0; }
  log "waiting up to $1 s for /tmp/bzg-timing.lock (load $(cut -d' ' -f1 /proc/loadavg))"
  flock -w "$1" -x /tmp/bzg-timing.lock bash -c '
    echo "$(date -u +%FT%TZ) timing lock held, load=$(cut -d" " -f1 /proc/loadavg)"
    for try in 1 2 3; do
      ROW="'"$ROW"'" TREE="'"$TREE"'" CHIP="'"$TCHIP"'" timeout 5400 bash "'"$HERE"'/chip_run.sh" \
        perf/bzg_batch/batch_bench.py --batch 1,4,8 --repeat 3 --trace \
        --fixture perf/size512/fixtures/cfcb_512.yaml --out "'"$JSON"'" \
        >> "'"$ROW"'/fairtime_c'"$TCHIP"'.log.$try" 2>&1 && break
      echo "$(date -u +%FT%TZ) timing leg attempt $try failed"
      sleep 30
    done'
  log "timing leg rc=$? json=$([ -s "$JSON" ] && echo yes || echo no)"
}

timing 900
log "grade fan-out starts"
ROW=$ROW TREE=$TREE RUN=$RUN bash "$HERE/grade_run.sh"
log "grade fan-out done"
timing 7200
log "chain done"
