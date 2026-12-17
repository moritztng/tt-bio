#!/bin/bash
# bzx-recensus measurement chain, qb2 card 2 (fleet lease qb2-card2). One device process at a time; the whole chain under one benchlock hold.
WT=/home/ttuser/.coworker/wt/bzx-recensus; cd $WT
O=$WT/perf/bzx_recensus/out; mkdir -p $O
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-recensus
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export BENCHLOCK_LOAD_WAIT_S=3600
log() { echo "$(date -u +%FT%TZ) $*" >> $O/chain.log; }
step() { local n=$1 tm=$2; shift 2
  [ -f $O/$n.done ] && return 0
  log "start $n: $*"
  timeout -s INT $tm "$@" > $O/$n.log 2>&1; local rc=$?
  log "end $n rc=$rc"; [ $rc = 0 ] && touch $O/$n.done; return $rc; }
# One benchlock hold for the whole chain: per-step locking let a multi-hour CPU reference run take the box
# between legs. Re-exec under the lock (retrying on its 5400 s wait timeout); inside, legs run back to back.
if [ -z "${BZX_LOCKED:-}" ]; then
  for i in 1 2 3 4 5 6 7 8; do log "chain waiting for benchlock (try $i)"
    BZX_LOCKED=1 $BL bzx-recensus -- bash "$0" >> $O/chain.nohup 2>&1; rc=$?
    [ $rc = 75 ] || exit $rc; done; exit 75; fi
locked() { step "$@"; }
X="$PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree $WT --size 512"
C="$PY perf/bzx_recensus/census.py"
log "chain start pid $$ main $(git rev-parse --short HEAD)"
locked timed_normal 3600 $X --repeat 4 --label normal --out $O/timed_normal.json
locked timed_fast 3600 $X --repeat 4 --label fast --fast --out $O/timed_fast.json
locked census_normal 3600 $C --reps 2 --phase-reps 2 --out $O/census_normal.json
locked census_fast 3600 $C --fast --reps 2 --phase-reps 2 --out $O/census_fast.json
locked notrace_normal 3600 $C --no-trace --reps 1 --phase-reps 2 --out $O/notrace_normal.json
locked abl_rec0 3600 $X --repeat 3 --recycles 0 --label rec0 --out $O/abl_rec0.json
locked abl_steps100 3600 $X --repeat 3 --steps 100 --label steps100 --out $O/abl_steps100.json
log "chain done"
