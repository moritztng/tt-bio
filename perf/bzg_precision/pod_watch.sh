#!/bin/bash
# Standalone pod watch over a running grade. The grade's own supervisor can die (it did at 12:19:56Z, on a
# sibling row's reset); the shard loops keep folding, so the charter's 10-minute watch has to outlive it.
# Kills this run's folds and writes $RUN/STOPPED the moment somebody outside the campaign appears on .33.
#   RUN=/home/ttuser/bzg/<row>/run1 nohup bash perf/bzg_precision/pod_watch.sh >> $RUN/watch.log 2>&1 &
# PAT is the pgrep pattern for the folds to kill; it defaults to the grade shards, and a timing A/B
# (perf/of3_4xpd/xmodel_ab.py) passes its own, so every kind of chip work this row runs is covered.
set -u
RUN=${RUN:?RUN=<run dir>}; EVERY=${EVERY:-120}; MISS_MAX=${MISS_MAX:-4}
PAT=${PAT:-perf/spd/bench.py.*--out $RUN/}
. "$(dirname "$0")/pod_lib.sh"
CLAIM_N0=${CLAIM_N0:-$(wc -l < $CLAIM)}
miss=0
while :; do
  if why=$(foreign); then
    echo "$(date -u +%FT%TZ) STOP: $why"; echo "$why" > $RUN/STOPPED
    pkill -INT -f "$PAT"; sleep 30
    pkill -KILL -f "$PAT"; exit 3
  fi
  if pgrep -f "$PAT" > /dev/null; then miss=0; else miss=$((miss + 1)); fi
  echo "$(date -u +%FT%TZ) watch ok load=$(cut -d' ' -f1 /proc/loadavg) folds=$(pgrep -cf "$PAT")"
  [ $miss -ge $MISS_MAX ] && { echo "$(date -u +%FT%TZ) no fold left, watch ends"; exit 0; }
  sleep $EVERY
done
