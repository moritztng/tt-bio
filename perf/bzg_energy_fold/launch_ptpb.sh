#!/bin/bash
# bzg-energy-fold step 2: pair_trans_pb_gfold on pair_trans_pb's live call, chips 10 and 11, guarded run_py.sh legs.
D=/home/ttuser/bzg/bzg-energy-fold
export BZG_DIR=$D
cd $D
R=$D/tt-bio/perf/bzg_census_main78/run_py.sh
P=perf/bzg_energy_fold/gfold_ptpb_probe.py
bash $R ptgfold_c10 10 $P --rounds 3 &
bash $R ptgfold_c11 11 $P --rounds 3 &
wait; date -u +%FT%TZ > $D/out/ptgfold.done
