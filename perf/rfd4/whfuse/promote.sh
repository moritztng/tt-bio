#!/bin/bash
# Keep one rfn-wh-fuse cell in .108's lend queue (spd-galaxy lend terms 12-17: one queued+running job per row), in
# name order. The cell is COPIED, not moved: the pool consumes the queue entry, so a cell that a JapanFold recall
# SIGINTed (rc 130) or that died would otherwise be skipped for good and its arm would sit half finished. A cell
# leaves pending only once it reports `out/<cell>/ok`, or after 6 fruitless tries, and the queued/running checks
# below keep a retry from ever running beside the attempt it retries. A retry resumes past the designs the attempt
# banked (`cell_resume.py`), so tries make progress and a run of recalls costs queue waits, not measurements.
#
# Two rates matter and only one is ours. Recalls are JapanFold's: an attempt lives 1-4 min and banks 2-4 designs.
# The re-queue is ours, and on the 10-min fleet tick it cost ~17 min of every 20-min cycle (12-18: 10 designs in
# 4.5 h). `promote_loop.sh` calls this every 60 s instead; the flock keeps the loop and the tick out of each other.
exec 9> /tmp/rfn-wh-fuse-promote.lock; flock -n 9 || exit 0
BOX=${BOX:-ubuntu@172.16.102.108}
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" '
  P=~/spd/pool; R=~/rfn/rfn-wh-fuse; mkdir -p $R/pending $R/out
  ls $P/queue | grep -q "^1-rfn-wh-fuse-" && exit 0
  for f in $P/running/*-1-rfn-wh-fuse-*.sh; do [ -e "$f" ] && [ ! -e "$f.end" ] && exit 0; done
  # A try only counts against the cap when it banked nothing: with cell_resume.py every other try is progress, and
  # a cell that needs 5 recall-shortened attempts for its 8 designs must not be given up on as a failure.
  n=$(ls $R/out/abg1/*/b1/measure-s*/*.cif 2>/dev/null | wc -l); prev=$(cat $R/out/abg1.cifs 2>/dev/null || echo -1)
  echo $n > $R/out/abg1.cifs; [ "$n" -gt "$prev" ] && [ "$prev" -ge 0 ] && progressed=1
  for f in $R/pending/1-rfn-wh-fuse-*.sh; do [ -e "$f" ] || exit 0
    c=$(basename $f .sh); c=${c#1-rfn-wh-fuse-}
    if [ -f $R/out/$c/ok ] || grep -qsx 0 $R/out/$c.rc; then mv $f $R/pending/done-$(basename $f); continue; fi
    [ -n "${progressed:-}" ] && echo 0 > $R/out/$c.tries   # the banked designs came from this cell
    t=$(( $(cat $R/out/$c.tries 2>/dev/null || echo 0) + 1 ))
    if [ $t -gt 6 ]; then mv $f $R/pending/failed-$(basename $f)
      echo "$(date -u +%FT%TZ) gave up on $(basename $f) after 6 fruitless tries" >> $R/promote.log; continue; fi
    echo $t > $R/out/$c.tries
    cp $f $P/queue/ && echo "$(date -u +%FT%TZ) promoted $(basename $f) (try $t)" >> $R/promote.log; exit 0
  done'
