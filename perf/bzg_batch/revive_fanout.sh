#!/bin/bash
# Revive this row's dead chips and fan the grade back out. `tt-smi -r` DOES revive a chip on .33 even though
# it exits 1 with "Error when re-initializing chips!" / "Query mappings failed on device 0": that error is the
# cluster-wide re-enumeration, poisoned by any other dead chip on the box. The heartbeat is the health signal,
# never the exit code, and a chip must NOT be reset twice inside a minute - the second reset restarts the
# ARC's own recovery, which is how seven chips went dead at 15:30Z.
#
#   ROW=/home/ttuser/bzg/bzg-batch-grade nohup setsid bash perf/bzg_batch/revive_fanout.sh > $ROW/revive_fanout.log 2>&1 &
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-batch-grade}
HERE=$(cd "$(dirname "$0")" && pwd)
CHIPS=${CHIPS:-24 25 26 27 28 30 31}
hb() { cat "/sys/class/tenstorrent/tenstorrent!$(( $1 - 8 ))/tt_heartbeat" 2>/dev/null; }
for c in $CHIPS; do
  [ "$(hb "$c")" != 4294967295 ] && { echo "$(date -u +%FT%TZ) chip $c already alive ($(hb "$c"))"; continue; }
  flock -x "/tmp/bzg-chip-$c.lock" -c "flock -x /tmp/bzg-reset.lock -c 'timeout 240 tt-smi -r $c >> $ROW/revive3.log 2>&1'"
  for _ in $(seq 1 12); do sleep 10; [ "$(hb "$c")" != 4294967295 ] && break; done
  echo "$(date -u +%FT%TZ) chip $c heartbeat $(hb "$c")"
  rm -f "$ROW/dirty_c$c"
done
echo "$(date -u +%FT%TZ) fanning the grade back out"
ROW=$ROW RUN=${RUN:-$ROW/run1} bash "$HERE/grade_run.sh"
