#!/bin/bash
# bzg-b8-determinism run 1 on .33: is a B=8 fold a function of the input and seed alone?
# Fix arm (wk/bzg-b8-firstblock in this tree): two fresh processes on chip 16, one each on 17 and 18.
# Control arm: two fresh processes on chip 19 with featurisation back on the global RNG.
R=/home/ttuser/bzg/bzg-b8-determinism
cd $R/tt-bio || exit 1
B="--width 8 --blocks 4"
L=perf/bzg_b8det/leg.sh
( bash $L p1_c16 16 16,48 $B --tag p1_c16 --out $R/out/p1_c16.json
  bash $L p2_c16 16 16,48 $B --tag p2_c16 --out $R/out/p2_c16.json ) &
bash $L p3_c17 17 17,49 $B --tag p3_c17 --out $R/out/p3_c17.json &
bash $L p4_c18 18 18,50 $B --tag p4_c18 --out $R/out/p4_c18.json &
( bash $L L1_c19 19 19,51 $B --legacy-rng --tag L1_c19 --out $R/out/L1_c19.json
  bash $L L2_c19 19 19,51 $B --legacy-rng --tag L2_c19 --out $R/out/L2_c19.json ) &
wait
echo "run1 done $(date -u +%FT%TZ)"
