#!/bin/bash
# bzg-stack-grade, six-lever stack: main dba0b950ea (PR #55-#61: kl-contract, kl-dit, kl-triattln, kl-sdpa,
# kl-swiglu, kl-trimul) vs main cabbcd14b0 (PR #53). Runs the 44-fold normal gate of tree `m6` on chip 27 (against
# run1/n0) and, in parallel, a cross-tree B=8 cfcb_512 ABBA on chip 26 (one fresh process per leg, tree_time.py;
# only the timed batches hold /tmp/bzg-timing.lock).
set -u
R=/home/ttuser/bzg/bzg-stack-grade; RUN=$R/run4; AB=$R/ab4
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python PY=/home/ttuser/bzg/env/bin/python
mkdir -p $RUN $AB; [ -e $RUN/n0 ] || cp -al $R/run1/n0 $RUN/n0    # hardlinks: grade.py's rglob skips symlinks
export ROW=$R DATA=$R/spd-data RUN XCHECK=0
. $R/m6/perf/bzg_precision/pod_lib.sh; CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }
( TREE=$R/m6 CHIPS=27 ARMS=m6 bash $R/m6/perf/bzg_precision/grade_glx.sh > $RUN/m6.log 2>&1
  log "m6 gate rc=$?"
  cd $R/m6 && $GPY perf/spd/grade.py $RUN --base n0 --test m6 --mode normal --data $R/spd-data \
    --out $R/grade_m6.md > $R/grade_m6.log 2>&1
  log "grade rc=$? -> $R/grade_m6.md" ) &
i=0
for t in base m6 m6 base base m6 m6 base; do
  i=$((i + 1))
  if why=$(foreign); then log "STOP before leg $i: $why"; echo "$why" > $AB/STOPPED; kill 0; exit 3; fi
  cd $R/$t && TT_VISIBLE_DEVICES=26 timeout 1800 $PY $R/full/perf/bzg_stack_grade/tree_time.py --root $R/$t \
    --out $AB/leg$i-$t.json > $AB/leg$i-$t.log 2>&1
  log "leg $i $t rc=$? $(grep -o '"s_fold": [0-9.]*' $AB/leg$i-$t.json 2>/dev/null)"
done
log "ab4 done"
wait
log "chain3 done"
