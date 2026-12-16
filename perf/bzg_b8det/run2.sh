#!/bin/bash
# bzg-b8-determinism run 2: the same question over a LONGER steady state (10 blocks = 80 folds a
# process). Fix arm: one process each on chips 16, 17, 18. Control: two processes on chip 19 with
# featurisation back on the global RNG, to see whether a steady block flips, not only block 0.
R=/home/ttuser/bzg/bzg-b8-determinism
cd $R/tt-bio || exit 1
B="--width 8 --blocks 10"
L=perf/bzg_b8det/leg.sh
bash $L q1_c16 16 16,48 $B --tag q1_c16 --out $R/out/q1_c16.json &
bash $L q2_c17 17 17,49 $B --tag q2_c17 --out $R/out/q2_c17.json &
bash $L q3_c18 18 18,50 $B --tag q3_c18 --out $R/out/q3_c18.json &
( bash $L M1_c19 19 19,51 $B --legacy-rng --tag M1_c19 --out $R/out/M1_c19.json
  bash $L M2_c19 19 19,51 $B --legacy-rng --tag M2_c19 --out $R/out/M2_c19.json ) &
wait
echo "run2 done $(date -u +%FT%TZ)"
