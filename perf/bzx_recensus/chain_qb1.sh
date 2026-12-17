#!/bin/bash
# bzx-recensus timed legs on qb1 p150a card 1 (the page cell's own hardware), under qb1 benchlock.
# Tree is a git archive of wk/bzx-recensus (main 314e0ad7d + perf/bzx_recensus), not a worktree.
WT=/home/ttuser/.coworker/wt/bzx-recensus-qb1; cd $WT
O=$WT/perf/bzx_recensus/out_qb1; mkdir -p $O
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bzx-recensus
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export BENCHLOCK_LOAD_WAIT_S=3600
log() { echo "$(date -u +%FT%TZ) $*" >> $O/chain.log; }
step() { local n=$1 tm=$2; shift 2
  [ -f $O/$n.done ] && return 0
  log "start $n: $*"
  timeout -s INT $tm "$@" > $O/$n.log 2>&1; local rc=$?
  log "end $n rc=$rc"; [ $rc = 0 ] && touch $O/$n.done; return $rc; }
locked() { local n=$1 tm=$2; shift 2; local i
  for i in 1 2 3 4 5 6; do step $n $tm $BL bzx-recensus -- "$@"; local rc=$?
    [ $rc = 75 ] || return $rc; log "$n benchlock timeout, retry $i"; done; }
X="$PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree $WT --size 512"
log "chain start pid $$ tree $(cat $WT/.tree_sha)"
locked timed_normal 5400 $X --repeat 4 --label normal --out $O/timed_normal.json
locked timed_fast 5400 $X --repeat 4 --label fast --fast --out $O/timed_fast.json
log "chain done"
