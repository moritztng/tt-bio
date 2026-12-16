#!/bin/bash
# bzg-pair-bfp8 step 1 on one Galaxy .33 chip: the z-touch byte probe, under the campaign's locks and watch.
#   nohup bash perf/bzg_pairz/probe.sh <chip> <tag> [extra args to z_bytes.py] >> $ROW/probe.log 2>&1 &
# Holds the chip lock across the reset and the run (a chip whose last process exited refuses the next open,
# and a sibling reset under a live run is the SIGBUS bzg-precision-graded chased), and the host-wide timing
# lock while timing (state/bzg/CHARTER.md: a second timed run on another chip moves the number more than the
# lever does).
set -u
CHIP=$1; TAG=$2; shift 2
CORES=$CHIP,$((CHIP + 32))   # the inner `bash -c` has no CHIP of its own, so the pinning is computed here
ROW=/home/ttuser/bzg/bzg-pair-bfp8; T=$ROW/tt-bio
mkdir -p $ROW/out $ROW/mcache

exec 9> /tmp/bzg-chip-$CHIP.lock
flock -w 7200 9 || { echo "$(date -u +%FT%TZ) $TAG: chip $CHIP busy for 2 h, giving up"; exit 4; }

cd $T
flock /tmp/bzg-reset.lock env PATH=/home/ttuser/bzg/env/bin:$PATH \
  timeout 300 tt-smi -r $CHIP >> $ROW/out/${TAG}_reset.log 2>&1
echo "$(date -u +%FT%TZ) $TAG: chip $CHIP reset rc=$?, waiting for the timing lock, load=$(cut -d' ' -f1 /proc/loadavg)"

# The watch starts with the run, not with the wait: it ends itself after MISS_MAX checks with nothing of ours
# running, and queued behind the timing lock there is nothing for it to see yet.
flock -w 10800 /tmp/bzg-timing.lock bash -c "
  set -u
  echo \"\$(date -u +%FT%TZ) $TAG has the timing lock, load=\$(cut -d' ' -f1 /proc/loadavg)\"
  cd $T
  RUN=$ROW PAT='bzg_pairz/z_bytes.py $ROW/out/$TAG' EVERY=60 bash perf/bzg_precision/pod_watch.sh \
    >> $ROW/watch.log 2>&1 &
  watch=\$!
  trap 'kill \$watch 2>/dev/null' EXIT
  env TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-pair-bfp8 \
      TT_METAL_CACHE=$ROW/mcache/c$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
    timeout 3600 taskset -c $CORES /home/ttuser/bzg/env/bin/python \
      perf/bzg_pairz/z_bytes.py $ROW/out/$TAG.jsonl $* >> $ROW/out/$TAG.log 2>&1"
rc=$?
echo "$(date -u +%FT%TZ) $TAG rc=$rc"
exit $rc
