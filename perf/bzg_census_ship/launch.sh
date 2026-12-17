#!/bin/bash
# bzg-census-ship: census of the shippable stack (wk/bzg-ship-cell) on .33 chips 0, 1, 2, 27.
# B=8 and 16-fold (diff_lanes engages at >= 16 folds per call) op/stage census, the diffusion step bubble at
# both widths, and the steady cell at both widths. Every leg goes through census/guard.sh before launch and
# every 5 min (run_burn.sh / run_py.sh / run.sh). Usage: launch.sh   (from the deployed tree's out dir parent)
D=/home/ttuser/bzg/bzg-census-ship
export BZG_DIR=$D DURATION_S=300
T=$D/tt-bio
cd $D
B="--reps 2 --top 40 --burn-s 3 --scope all"
( bash $T/perf/bzg_power/run_burn.sh cs_b8_c0 0 --batch 8 $B
  bash $T/perf/bzg_power/run_burn.sh cs_b16_c0 0 --batch 16 $B ) &
( bash $T/perf/bzg_power/run_burn.sh cs_b16_c2 2 --batch 16 $B
  bash $T/perf/bzg_power/run_burn.sh cs_b8_c2 2 --batch 8 $B ) &
( bash $T/perf/bzg_census_main78/run_py.sh cs_bub8_c1 1 perf/bzg_census_main78/step_bubble.py --batch 8
  bash $T/perf/bzg_census_main78/run_py.sh cs_bub16_c1 1 perf/bzg_census_main78/step_bubble.py --batch 16 ) &
( bash $T/perf/bzg_cell1/run.sh cs_cell16_c27 27 --width 16
  bash $T/perf/bzg_cell1/run.sh cs_cell8_c27 27 --width 8 ) &
wait; date -u +%FT%TZ > $D/out/launch.done
