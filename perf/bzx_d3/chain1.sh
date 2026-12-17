#!/bin/bash
# bzx-diffusion-d3 chain1: per-region synced walls + per-program device profile of ONE diffusion step at 512.
# The profile leg runs with --recycles 0: the trunk's recycle count changes no diffusion-step shape or program,
# and the device profiler budgets ~350 KB of CSV per DISPATCHED op, so a 4-pass trunk precursor would write
# ~8 GB before the step the table is about (PLAYBOOKS ACCELERATE, rule 4). The wall leg keeps the page recycles.
WT=/home/ttuser/.coworker/wt/bzx-diffusion-d3
cd $WT || exit 1
OUTD=$WT/perf/bzx_d3/out; mkdir -p $OUTD
PYW=/home/ttuser/tt-bio-dev/env/bin/python3
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-d3
echo "start $(date -u +%FT%TZ) free=$(df -BG --output=avail /home/ttuser | tail -1)"

~/.coworker/scripts/benchlock.sh worker:bzx-diffusion-d3 -- timeout 2400 env PYTHONPATH=$WT $PYW \
  perf/bzx_d3/step_census.py --mode wall --reps 5 --warm-steps 4 --out $OUTD/wall_base.json
echo "wall rc=$? $(date -u +%FT%TZ)"

( export TT_METAL_HOME=/home/ttuser/tt-metal-b2z
  export PYTHONPATH=$WT:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME
  unset LD_LIBRARY_PATH
  export PATH=/home/ttuser/tt-bio-dev/env/bin:$PATH
  rm -rf $OUTD/prof_base
  timeout 3600 $PYW -m tracy -r --no-op-info-cache --op-support-count 60000 -o $OUTD/prof_base -- \
    perf/bzx_d3/step_census.py --mode profile --reps 3 --warm-steps 4 --recycles 0 --out $OUTD/prof_base.json )
echo "prof rc=$? $(date -u +%FT%TZ) free=$(df -BG --output=avail /home/ttuser | tail -1)"

env PYTHONPATH=$WT $PYW perf/bzx_d3/step_report.py $OUTD/prof_base --reps 3 --out $OUTD/split_base.json \
  > $OUTD/split_base.txt 2>&1
echo "report rc=$? $(date -u +%FT%TZ)"
tail -45 $OUTD/split_base.txt
echo "chain1 done $(date -u +%FT%TZ)"
