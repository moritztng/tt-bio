#!/bin/bash
# bzx-census measurement chain, qb2 card 0. One device process at a time.
WT=/home/ttuser/.coworker/wt/bzx-census; cd $WT
O=$WT/perf/bzx_census/out; mkdir -p $O
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-census
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export BENCHLOCK_LOAD_WAIT_S=3600
log() { echo "$(date -u +%FT%TZ) $*" >> $O/chain.log; }
step() { local n=$1 tm=$2; shift 2
  [ -f $O/$n.done ] && return 0
  log "start $n: $*"
  timeout -s INT $tm "$@" > $O/$n.log 2>&1; local rc=$?
  log "end $n rc=$rc"; [ $rc = 0 ] && touch $O/$n.done; return $rc; }
locked() { local n=$1 tm=$2; shift 2; local i
  for i in 1 2 3 4; do step $n $tm $BL bzx-census -- "$@"; local rc=$?
    [ $rc = 75 ] || return $rc; log "$n benchlock timeout, retry $i"; done; }
X="$PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree $WT --size 512"
log "chain start pid $$"
step census_normal 3600 $PY perf/bzx_census/census.py --reps 3 --phase-reps 2 --out $O/census_normal.json
step census_fast 3600 $PY perf/bzx_census/census.py --fast --reps 3 --phase-reps 2 --out $O/census_fast.json
step abtrace_normal 3600 $X --repeat 3 --ab-trace --label abtrace --out $O/abtrace_normal.json
step census2_normal 3600 $PY perf/bzx_census/census.py --reps 3 --phase-reps 2 --out $O/census2_normal.json
step census2_fast 3600 $PY perf/bzx_census/census.py --fast --reps 3 --phase-reps 2 --out $O/census2_fast.json
step replay_normal 3600 $PY perf/bzx_census/replay.py --out $O/replay_normal.json
step replay_fast 3600 $PY perf/bzx_census/replay.py --fast --out $O/replay_fast.json
step replay2_normal 3600 $PY perf/bzx_census/replay.py --pf-call 150 --out $O/replay2_normal.json
step replay2_fast 3600 $PY perf/bzx_census/replay.py --fast --out $O/replay2_fast.json
locked timed_normal 3600 $X --repeat 4 --label normal --out $O/timed_normal.json
locked timed_fast 3600 $X --repeat 4 --label fast --fast --out $O/timed_fast.json
locked abl_rec0 3600 $X --repeat 3 --recycles 0 --label rec0 --out $O/abl_rec0.json
locked abl_steps100 3600 $X --repeat 3 --steps 100 --label steps100 --out $O/abl_steps100.json
log "chain done"
