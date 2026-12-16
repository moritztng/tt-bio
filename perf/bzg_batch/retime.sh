#!/usr/bin/env bash
# Re-take the FAIR-cell B=1/4/8 timing leg on a QUIET host.
# The first leg (15:18-15:29Z) ran at loadavg 11-21 because three sibling rows were folding: its AICLK was
# clean (median 1343 MHz) but the campaign rule is single-digit loadavg or the cell is void, and the two arms
# did not even see the same load. This waits for this row's own fan-out to leave the host, then for the box to
# go quiet, and only then takes the lock and re-times.
#
#   ROW=/home/ttuser/bzg/bzg-batch-grade nohup setsid bash perf/bzg_batch/retime.sh > $ROW/retime.log 2>&1 &
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-batch-grade}
TREE=${TREE:-$ROW/tt-bio}
TCHIP=${TCHIP:-29}
LOADMAX=${LOADMAX:-6}
OUT=${OUT:-$ROW/out/fairtime_quiet_c$TCHIP.json}
HERE=$(cd "$(dirname "$0")" && pwd)
log() { echo "$(date -u +%FT%TZ) $*"; }
load() { cut -d' ' -f1 /proc/loadavg; }

[ -s "$OUT" ] && { log "already have $OUT"; exit 0; }
log "waiting for this row's grade fan-out to finish (load $(load))"
for _ in $(seq 1 480); do pgrep -f 'bzg_batch/grade_batch[.]py' > /dev/null || break; sleep 60; done
log "fan-out gone, waiting for the box to go quiet (< $LOADMAX)"
for _ in $(seq 1 90); do
  awk -v l="$(load)" -v m="$LOADMAX" 'BEGIN{exit !(l < m)}' && break
  sleep 60
done
log "load $(load), queueing on the campaign timing lock"
flock -w 7200 -x /tmp/bzg-timing.lock bash -c '
  echo "$(date -u +%FT%TZ) timing lock held, load=$(cut -d" " -f1 /proc/loadavg)"
  for try in 1 2 3; do
    ROW="'"$ROW"'" TREE="'"$TREE"'" CHIP="'"$TCHIP"'" timeout 5400 bash "'"$HERE"'/chip_run.sh" \
      perf/bzg_batch/batch_bench.py --batch 1,4,8 --repeat 3 --trace \
      --fixture perf/size512/fixtures/cfcb_512.yaml --out "'"$OUT"'" \
      >> "'"$ROW"'/retime_c'"$TCHIP"'.log.$try" 2>&1 && break
    echo "$(date -u +%FT%TZ) retime attempt $try failed"
    sleep 30
  done'
log "retime rc=$? json=$([ -s "$OUT" ] && echo yes || echo no) load=$(load)"
