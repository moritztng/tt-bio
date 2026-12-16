#!/bin/bash
# The split showed dit_hifi2 already sets the conditioning projections to HiFi2 (h2 digests == d2 digests), so
# the pair's loss is all dit_hifi2 and dit_cond_hifi2 alone passes. The orchestrator asked for D-CG
# (dit_cond_grid, PR #51) graded as one stack with D-H2; this grades the surviving half with it:
#   cs = normal + dit_cond_hifi2 + dit_cond_grid, vs a fresh n0 on main 163e45960 (run1's n0 predates #51).
#
#   nohup bash perf/bzg_dh2/stack.sh > /home/ttuser/bzg/bzg-dh2-grade/stack.log 2>&1 &
#
# Chips 11 16 17 = n0, 18 19 28 = cs, 29 = card-independence probe of cs. Then the B=8 timing A/B on chip 28.
set -u
ROW=${ROW:-/home/ttuser/bzg/bzg-dh2-grade}
RUN=$ROW/run3
LEV=+dit_cond_hifi2+dit_cond_grid
PY=/home/ttuser/bzg/env/bin/python
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
cd $ROW/tt-bio || exit 1
log() { echo "$(date -u +%FT%TZ) $*"; }
mkdir -p $RUN

export ROW TREE=$ROW/tt-bio DATA=$ROW/spd-data RUN CHIPS="11 16 17 18 19 28"
export ARMS="n0 cs:L=$LEV"
export IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
setsid nohup bash perf/bzg_precision/grade_glx.sh > $ROW/run3.log 2>&1 &
log "grade pid $!"
sleep 20
RUN=$RUN setsid nohup bash perf/bzg_precision/pod_watch.sh >> $RUN/watch.log 2>&1 &
log "watch pid $!"

# card independence: cs's seed-101 folds of three inputs on chip 29; digests must equal chip 18/19/28's
out=$RUN/x2/c29; mkdir -p $out $RUN/mcache
[ -d $RUN/mcache/c29 ] || cp -a $ROW/run1/mcache/c29 $RUN/mcache/c29 2>/dev/null || mkdir -p $RUN/mcache/c29
( exec 7> /tmp/bzg-chip-29.lock; flock -w 600 7 || exit 4
  PYTHONPATH=$ROW/tt-bio TT_METAL_CACHE=$RUN/mcache/c29 TT_VISIBLE_DEVICES=29 TT_BIO_LEASE_CARDS=29 \
  TT_BIO_LEASE_HOLDER=worker:bzg-dh2-grade taskset -c 29,61 env OMP_NUM_THREADS=2 \
  TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
  timeout 10800 $PY perf/spd/bench.py --model boltz2 --data $ROW/spd-data --out $out --chip 29 \
    --arm "cs:L=$LEV" --inputs 9TH6,9HL2,9DBP --seed 101 --warm 0 > $out/bench.log 2>&1 ) &
log "xprobe pid $!"
sleep 30

for i in $(seq 1 300); do
  [ -s $RUN/STOPPED ] && { log "STOPPED: $(cat $RUN/STOPPED)"; exit 3; }
  n=$(pgrep -cf "spd/bench.py.*$RUN/" || true)
  [ "${n:-0}" = 0 ] && break
  [ $((i % 10)) = 1 ] && log "folds=$n load=$(cut -d' ' -f1 /proc/loadavg)"
  sleep 60
done

log "scoring cs"
$GPY perf/spd/grade.py $RUN --base n0 --test cs --mode normal --data $ROW/spd-data \
  --out $ROW/grade_cs.md > $ROW/grade_cs.log 2>&1
log "cs rc=$? -> $ROW/grade_cs.md"
for f in 9TH6 9HL2 9DBP; do
  a=$(md5sum $RUN/cs/c*/coords_${f}_s101.pt 2>/dev/null | cut -c1-16); b=$(md5sum $out/coords_${f}_s101.pt 2>/dev/null | cut -c1-16)
  log "xprobe $f grade=$a c29=$b $([ -n "$a" ] && [ "$a" = "$b" ] && echo SAME || echo DIFF)"
done

GRUN=$RUN TAG=cs LEV=$LEV OUT=$ROW/timing3 CHIP=28 bash perf/bzg_dh2/timing.sh
log "stack done"
