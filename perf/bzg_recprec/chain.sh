#!/bin/bash
# Serial legs for bzg-recycle-precision on one chip, with the pod watch over them. A timing leg cannot share
# the host with anything (state/bzg/PRECISION.md: the same lever group read -0.17 s at loadavg 17-137 and
# -0.282 s at loadavg 1), so the legs run one after another, never side by side.
#
#   nohup bash perf/bzg_recprec/chain.sh <chip> <pairs> <tag:levers> [<tag:levers> ...] >> $ROW/chain.log 2>&1 &
set -u
CHIP=$1; PAIRS=$2; shift 2
ROW=/home/ttuser/bzg/bzg-recycle-precision; T=$ROW/tt-bio
cd $T
RUN=$ROW PAT="xmodel_ab.py.*--out $ROW/" nohup bash perf/bzg_precision/pod_watch.sh >> $ROW/watch.log 2>&1 &
WATCH=$!
for leg in "$@"; do
  tag=${leg%%:*}; lev=${leg#*:}
  [ -e $ROW/STOPPED ] && { echo "$(date -u +%FT%TZ) STOPPED, no more legs"; break; }
  echo "$(date -u +%FT%TZ) leg $tag levers=$lev waiting for the host timing lock, load=$(cut -d' ' -f1 /proc/loadavg)"
  # One timing leg on .33 at a time, whoever runs it: a second one on another chip moves the fold by more
  # than these levers do. Every BZG row that times something should take this lock.
  flock -w 7200 /tmp/bzg-timing.lock bash -c "
    echo \"\$(date -u +%FT%TZ) leg $tag has the timing lock, load=\$(cut -d' ' -f1 /proc/loadavg)\"
    TT_BIO_LEVERS='+$lev' bash perf/bzg_recprec/ab_pair.sh $CHIP cfcb $PAIRS $lev $tag"
done
kill $WATCH 2>/dev/null
echo "$(date -u +%FT%TZ) chain done"
