#!/bin/bash
# The row's remaining chip work in one detached chain, so nothing waits for an agent turn:
# the queued timing legs (serial, each under the host-wide timing lock), then the 44-fold release
# accuracy grade over all 8 chips (arms n0 vs rec). The grade loads the host on purpose and no timing
# leg may run beside it, which is why it goes last.
#
#   nohup setsid bash perf/bzg_recprec/legs_then_grade.sh >> $ROW/legs_then_grade.log 2>&1 &
set -u
ROW=/home/ttuser/bzg/bzg-recycle-precision; T=$ROW/tt-bio
cd $T
bash perf/bzg_recprec/chain.sh 0 12 \
  "g1flat:trimul_t1b8,trimul_t1g8,triatt_ln_b8,triatt_ln_b8g,transition_b8" \
  "rec2:recyc_b8"
[ -e $ROW/STOPPED ] && { echo "$(date -u +%FT%TZ) STOPPED, no grade"; exit 3; }
echo "$(date -u +%FT%TZ) timing legs done, starting the grade"
ROW=$ROW TREE=$T CHIPS="0 1 2 3 4 5 6 7" ARMS="n0 rec:L=+recyc_b8" RUN=$ROW/run1 \
  DATA=/home/ttuser/bzg/bzg-precision-graded/spd-data \
  bash perf/bzg_precision/grade_glx.sh >> $ROW/run1.log 2>&1
echo "$(date -u +%FT%TZ) grade rc=$?"
