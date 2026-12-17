#!/bin/bash
# bzg-trunk-kern step 1c: T1 ablation on its shipped auto-L1 route (harness fix + auto_l1 accepts T1_ABL), and the
# sdpa_tail softmax-plumbing split of the 0.71 ms no-QK/PV/EXP floor. Guarded run_py.sh legs on chips 3 and 11.
D=/home/ttuser/bzg/bzg-trunk-kern
export BZG_DIR=$D
T=$D/tt-bio
cd $D
R=$T/perf/bzg_census_main78/run_py.sh
P=perf/bzg_trunk_kern/abl_trunk.py
bash $R abl3_t1_c3 3 $P --kernel t1 &
bash $R abl3_sdpa_c11 11 $P --kernel sdpa --only base,no_mm_exp,no_max,no_sub,no_sumpack,no_qkt_pack,floor_no_max,floor_no_sub,floor_no_sumpack,floor_no_qkt_pack,floor_no_softmax_moves,floor_compute_only,base_again &
wait; date -u +%FT%TZ > $D/out/abl3.done
