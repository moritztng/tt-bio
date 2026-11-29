#!/bin/bash
# Card-free host freeze probe (D-dfd-orch-130). No device, nice, 4 threads: qb2 is loaded.
WT=/home/ttuser/.coworker/wt/dfd-perf; OUT=/home/ttuser/scratch/dfd/host
exec 9>$OUT/freeze1.runlock; flock -n 9 || exit 0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$WT" || exit 1
s=$(date +%s)
PYTHONPATH=$WT nice -n 15 timeout 21600 /home/ttuser/tt-bio-dev/env/bin/python \
  $WT/artifacts/dfd-perf/scripts/hostfreeze.py --seeds 20 --unseeded 3 \
  --out $OUT/freeze1.json >> $OUT/freeze1.log 2>&1
echo "freeze1: rc=$? wall_s=$(( $(date +%s) - s )) $(date -u +%FT%TZ)" >> $OUT/freeze1.log
