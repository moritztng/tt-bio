#!/bin/bash
# Move the next rfn-wh-census3 cell from ~/rfn/rfn-wh-census3/pending into .108's lend queue when none of the row's
# cells is queued or running (spd-galaxy's lend terms: one job per row). Pending cells go in name order.
BOX=${BOX:-ubuntu@172.16.102.108}
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" '
  P=~/spd/pool; R=~/rfn/rfn-wh-census3
  ls $P/queue | grep -q "^1-rfn-wh-census3-" && exit 0
  for f in $P/running/*-1-rfn-wh-census3-*.sh; do [ -e "$f" ] && [ ! -e "$f.end" ] && exit 0; done
  for f in $R/pending/*.sh; do [ -e "$f" ] || exit 0
    c=$(basename $f .sh); c=${c#1-rfn-wh-census3-}
    if [ -f $R/out/$c/ok ]; then mv $f $R/pending/done-$(basename $f); continue; fi
    mv $f $P/queue/ && echo "$(date -u +%FT%TZ) promoted $(basename $f)" >> $R/promote.log; exit 0
  done'
