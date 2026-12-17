#!/bin/bash
# bzg-energy-fold step 1: trimul_t1_gfold on T1's live call (float64 parity + interleaved ms/mJ burns), chips 3 and 4,
# guarded run_py.sh legs (guard before launch and every 5 min, tt-smi -r of our chip only).
D=/home/ttuser/bzg/bzg-energy-fold
export BZG_DIR=$D
cd $D
R=$D/tt-bio/perf/bzg_census_main78/run_py.sh
P=perf/bzg_energy_fold/gfold_probe.py
bash $R gfold_c3 3 $P --rounds 3 &
bash $R gfold_c4 4 $P --rounds 3 &
wait; date -u +%FT%TZ > $D/out/gfold.done
