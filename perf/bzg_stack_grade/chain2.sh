#!/bin/bash
# bzg-stack-grade, full stack: main 809f1c330b (PR #55-#59: kl-contract, kl-dit, kl-triattln, kl-sdpa, kl-swiglu)
# vs main cabbcd14b0 (PR #53). 44-fold normal gate of tree `full` on chip 27 against run1/n0 (chip 26), then a
# cross-tree B=8 cfcb_512 ABBA on chip 26 (one fresh process per leg, tree_time.py), after stack_ab.py frees it.
set -u
R=/home/ttuser/bzg/bzg-stack-grade; RUN=$R/run3; AB=$R/ab3
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python PY=/home/ttuser/bzg/env/bin/python
mkdir -p $RUN $AB; [ -e $RUN/n0 ] || cp -al $R/run1/n0 $RUN/n0    # hardlinks: grade.py's rglob skips symlinks
export ROW=$R DATA=$R/spd-data RUN XCHECK=0
. $R/base/perf/bzg_precision/pod_lib.sh; CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }
TREE=$R/full CHIPS=27 ARMS=full bash $R/base/perf/bzg_precision/grade_glx.sh > $RUN/full.log 2>&1
log "full gate rc=$?"
cd $R/base && $GPY perf/spd/grade.py $RUN --base n0 --test full --mode normal --data $R/spd-data --out $R/grade_full.md > $R/grade_full.log 2>&1
log "grade rc=$? -> $R/grade_full.md"
while pgrep -f 'perf/bzg_stack_grade/stack_ab.py' > /dev/null; do sleep 30; done
log "chip 26 free (stack_ab done)"
i=0
for t in base full full base base full full base; do
  i=$((i + 1))
  if why=$(foreign); then log "STOP before leg $i: $why"; echo "$why" > $AB/STOPPED; exit 3; fi
  cd $R/$t && TT_VISIBLE_DEVICES=26 timeout 1800 $PY $R/full/perf/bzg_stack_grade/tree_time.py --root $R/$t \
    --out $AB/leg$i-$t.json > $AB/leg$i-$t.log 2>&1
  log "leg $i $t rc=$? $(grep -o '"s_fold": [0-9.]*' $AB/leg$i-$t.json 2>/dev/null)"
done
log "ab3 done"
