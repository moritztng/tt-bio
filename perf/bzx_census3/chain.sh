#!/bin/bash
# bzx-census3 chain, qb2 card 0. Same legs and instrument as bzx-recensus (perf/bzx_recensus), so the tables compare.
# Tracy step profile first, outside the lock (device time per program, not a wall); then the timed legs under ONE benchlock hold.
WT=/home/ttuser/.coworker/wt/bzx-census3; cd $WT
O=$WT/perf/bzx_census3/out; mkdir -p $O
PY=/home/ttuser/tt-bio-dev/env/bin/python
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-census3
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export BENCHLOCK_LOAD_WAIT_S=3600
log() { echo "$(date -u +%FT%TZ) $*" >> $O/chain.log; }
step() { local n=$1 tm=$2; shift 2
  [ -f $O/$n.done ] && return 0
  log "start $n: $*"
  timeout -s INT $tm "$@" > $O/$n.log 2>&1; local rc=$?
  log "end $n rc=$rc"; [ $rc = 0 ] && touch $O/$n.done; return $rc; }
if [ -z "${BZX_LOCKED:-}" ]; then
  # Step profile: per-program device time of one traced diffusion step on this main (bzx_d3 instrument).
  if [ ! -f $O/prof.done ]; then log "start prof"
    ( export TT_METAL_HOME=/home/ttuser/tt-metal-b2z
      export PYTHONPATH=$WT:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME
      unset LD_LIBRARY_PATH; export PATH=/home/ttuser/tt-bio-dev/env/bin:$PATH
      rm -rf $O/prof
      timeout 2400 python3 -m tracy -r --no-op-info-cache --op-support-count 60000 -o $O/prof -- \
        perf/bzx_d3/step_census.py --mode profile --reps 3 --warm-steps 4 --recycles 0 --out $O/prof.json ) > $O/prof.log 2>&1
    r=$?; log "end prof rc=$r"
    env PYTHONPATH=$WT $PY perf/bzx_d3/step_report.py $O/prof --reps 3 --out $O/split.json > $O/split.txt 2>&1 \
      && touch $O/prof.done; log "report rc=$?"; rm -rf $O/prof/.logs 2>/dev/null; fi
  for i in 1 2 3 4 5 6 7 8; do log "chain waiting for benchlock (try $i)"
    BZX_LOCKED=1 $BL worker:bzx-census3 -- bash "$0" >> $O/chain.nohup 2>&1; rc=$?
    [ $rc = 75 ] || break; done
  log "locked part rc=$rc"
  log "chain done"; exit 0; fi
X="$PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree $WT --size 512"
C="$PY perf/bzx_census3/census.py"
log "chain start pid $$ main $(git rev-parse --short HEAD)"
step timed_normal 3600 $X --repeat 5 --label normal --out $O/timed_normal.json
step timed_fast 3600 $X --repeat 4 --label fast --fast --out $O/timed_fast.json
step abl_rec0 3600 $X --repeat 3 --recycles 0 --label rec0 --out $O/abl_rec0.json
step abl_steps100 3600 $X --repeat 3 --steps 100 --label steps100 --out $O/abl_steps100.json
step census_normal 3600 $C --reps 2 --phase-reps 2 --out $O/census_normal.json
step notrace_normal 3600 $C --no-trace --reps 1 --phase-reps 2 --out $O/notrace_normal.json
log "locked legs done"
