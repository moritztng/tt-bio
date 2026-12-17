#!/bin/bash
# 44-fold BH FAST grade of `fast - acc_off` (bzx-orchestrator decision 2026-12-16T07:48Z): acc_off buys no time on
# the page cell (+0.011 s, one process per arm) and moves the pose, so check that dropping it from LEVERS_FAST
# keeps (or improves) accuracy before the commit. Same inputs and seeds as grade_run.sh; chained behind screen4
# so the accuracy run does not sit inside a benchlocked timed screen.
#   f0 = Boltz-2 BH --fast as shipped; fna = --fast minus acc_off
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
RUN=${RUN:-$WT/perf/bzx_precision/run4} ARMS=${ARMS:-"f0:fast fna:fast:L=-acc_off"} \
  bash $WT/perf/bzx_precision/grade_run.sh
