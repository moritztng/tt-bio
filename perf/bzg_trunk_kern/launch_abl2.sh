#!/bin/bash
# bzg-trunk-kern step 1b: is the 13 ms T1 base (auto L1 output route) specific to call 3, and the call-to-call spread
# of pair_trans_pb. Guarded run_py.sh legs on chips 4 and 10.
D=/home/ttuser/bzg/bzg-trunk-kern
export BZG_DIR=$D
T=$D/tt-bio
cd $D
R=$T/perf/bzg_census_main78/run_py.sh
P=perf/bzg_trunk_kern/abl_trunk.py
bash $R abl_t1_c4_call7 4 $P --kernel t1 --call 7 --only base,base_dram,compute_only,dm_only,base_again &
bash $R abl_ptpb_c10_call7 10 $P --kernel ptpb --call 7 &
wait; date -u +%FT%TZ > $D/out/abl2.done
