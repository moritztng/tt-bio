#!/bin/bash
# bzg-trunk-kern step 1: live-call stage ablation of the three trunk kernels on .33 chips 3, 4, 10, 11.
# One kernel per chip, sdpa repeated on chip 11 for the spread. Every leg goes through census/guard.sh before
# launch and every 5 min (run_py.sh). Usage: bash launch_abl.sh   (deployed tree under $D/tt-bio)
D=/home/ttuser/bzg/bzg-trunk-kern
export BZG_DIR=$D
T=$D/tt-bio
cd $D
R=$T/perf/bzg_census_main78/run_py.sh
P=perf/bzg_trunk_kern/abl_trunk.py
bash $R abl_sdpa_c3 3 $P --kernel sdpa &
bash $R abl_t1_c4 4 $P --kernel t1 &
bash $R abl_ptpb_c10 10 $P --kernel ptpb &
bash $R abl_sdpa_c11 11 $P --kernel sdpa --call 7 &
wait; date -u +%FT%TZ > $D/out/abl.done
