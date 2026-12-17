#!/bin/bash
# bzg-stack-grade chain4: confirm or clear the marginal irmsd FAIL of the six-lever stack (m6, main dba0b950ea)
# vs base cabbcd14b0 (PR #53) by doubling the seed count. run4 graded seeds 101-104 (44 paired folds) and failed
# on irmsd alone (+0.1776 A, CI [+0.0066, +0.3942]) while every other metric's CI spanned 0; the excess comes
# from three complexes neither arm docks. Here both arms fold seeds 105-108 (n0 on chip 26, m6 on chip 27) and
# grade.py re-grades run4 + run5 together -> 88 paired folds.
set -u
R=/home/ttuser/bzg/bzg-stack-grade; RUN=$R/run5
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
mkdir -p $RUN
log() { echo "$(date -u +%FT%TZ) $*"; }
( ROW=$R DATA=$R/spd-data RUN=$RUN XCHECK=0 TREE=$R/base CHIPS=26 ARMS=n0 EXTRA="--seed 105" \
    bash $R/m6/perf/bzg_precision/grade_glx.sh > $RUN/n0.log 2>&1; log "n0 arm rc=$?" ) &
( ROW=$R DATA=$R/spd-data RUN=$RUN XCHECK=0 TREE=$R/m6 CHIPS=27 ARMS=m6 EXTRA="--seed 105" \
    bash $R/m6/perf/bzg_precision/grade_glx.sh > $RUN/m6.log 2>&1; log "m6 arm rc=$?" ) &
wait
if [ -e $RUN/STOPPED ]; then log "STOPPED: $(cat $RUN/STOPPED)"; exit 3; fi
cd $R/m6 && $GPY perf/spd/grade.py $R/run4 $RUN --base n0 --test m6 --mode normal --data $R/spd-data \
  --out $R/grade_m6_8seed.md > $R/grade_m6_8seed.log 2>&1
log "grade rc=$? -> $R/grade_m6_8seed.md"
log "chain4 done"
