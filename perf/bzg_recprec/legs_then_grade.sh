#!/bin/bash
# The row's remaining timing legs as one detached chain on chip 0 (chips 0-3 are this row's since 14:40Z), each
# leg serial under the host-wide timing lock, so nothing waits for an agent turn:
#   p2flat  the widest bfp8 trunk set in the inventory, flat on all four passes (the ceiling of this lever class)
#   rec2    recyc_b8 as built (the G1 set on passes 0..2, the served set on the last), re-taken on a quiet host
# No grade here: whether one is worth chip time is decided from these two legs (state/bzg/RECPREC.md).
#
#   nohup setsid bash perf/bzg_recprec/legs_then_grade.sh >> $ROW/legs_then_grade.log 2>&1 &
set -u
ROW=/home/ttuser/bzg/bzg-recycle-precision; T=$ROW/tt-bio
cd $T
bash perf/bzg_recprec/chain.sh 0 12 \
  "p2flat:trimul_t1b8,trimul_t1g8,triatt_ln_b8,triatt_ln_b8g,transition_b8,trimul_t1w8,trimul_b8in,trunk_hifi2,opm_b8,opm_b8cfg,trimul_bres,trimul_bres_bh,trimul_bres_b8,trimul_bres_hifi2" \
  "rec2:recyc_b8"
