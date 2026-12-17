#!/bin/bash
# bzg-stack-grade, stack pass: 44-fold normal gate of the stack tree `st` (main PR #55 + kl-dit e298a57a06) on chip 27
# against run1/n0 (main cabbcd14b0, chip 26), then the B=8 cfcb_512 stack ABBA on chip 26 behind /tmp/bzg-timing.lock.
set -u
R=/home/ttuser/bzg/bzg-stack-grade; RUN=$R/run2
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
mkdir -p $RUN; [ -e $RUN/n0 ] || cp -al $R/run1/n0 $RUN/n0    # hardlinks: grade.py rglob skips symlinks
export ROW=$R DATA=$R/spd-data RUN XCHECK=0
TREE=$R/st CHIPS=27 ARMS=st bash $R/base/perf/bzg_precision/grade_glx.sh > $RUN/st.log 2>&1
echo "$(date -u +%FT%TZ) st gate rc=$?"
cd $R/base && $GPY perf/spd/grade.py $RUN --base n0 --test st --mode normal --data $R/spd-data --out $R/grade_st.md > $R/grade_st.log 2>&1
echo "$(date -u +%FT%TZ) grade rc=$? -> $R/grade_st.md"
cd $R/st && TT_VISIBLE_DEVICES=26 timeout 3600 /home/ttuser/bzg/env/bin/python perf/bzg_stack_grade/stack_ab.py --pairs 4 --quiet-wait 1800 --out $R/stack_ab_c26.json > $R/stack_ab.log 2>&1
echo "$(date -u +%FT%TZ) stack_ab rc=$?"
