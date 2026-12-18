#!/bin/bash
# Re-queue the next abg1 grade cell within a minute of a recall instead of on the 10-min fleet tick, and pull the
# finished designs to pc. One loop at a time (flock), bounded lifetime, own log. The lend terms are unchanged: this
# never puts a second rfn-wh-fuse job in .108's pool, it only stops our own cell from idling in the gap.
#   bash promote_loop.sh [SECONDS_TOTAL] [PERIOD_S]
set -u
WT=$(cd "$(dirname "$0")/../../.." && pwd); S=/home/moritz/.coworker/state/rfn/whfuse
TOTAL=${1:-36000} PERIOD=${2:-60}
exec 9> /tmp/rfn-wh-fuse-promote-loop.lock; flock -n 9 || { echo "another loop holds the lock"; exit 0; }
end=$(( $(date +%s) + TOTAL )); i=0
while [ "$(date +%s)" -lt $end ]; do
  bash $WT/perf/rfd4/whfuse/promote.sh
  i=$((i + 1))
  if [ $((i % 5)) = 0 ]; then
    mkdir -p $S
    timeout 180 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=10" --exclude 'cif/' --exclude '*.partial-*' \
      ubuntu@172.16.102.108:rfn/rfn-wh-fuse/out/ ubuntu@172.16.102.108:rfn/rfn-wh-fuse/promote.log $S/ 2>/dev/null
    for arm in cand-a base-a base-b cand-b; do
      printf '%s %s ' "$arm" "$(ls $S/abg1/$arm/b1/measure-s*/*.cif 2>/dev/null | wc -l)"
    done; echo "$(date -u +%FT%TZ)"
  fi
  sleep $PERIOD
done
echo "$(date -u +%FT%TZ) loop lifetime over"
