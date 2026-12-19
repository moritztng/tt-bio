#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-grid
cd "$WT" || exit 1
OUTD=$WT/perf/bzx_dit_grid/out
mkdir -p "$OUTD"
PYW=/home/ttuser/tt-bio-dev/env/bin/python3
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bzx-dit-grid
echo "start $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) free=$(df -BG --output=avail /home/ttuser | tail -1)"
( export TT_METAL_HOME=/home/ttuser/tt-metal-b2z
  export PYTHONPATH=$WT:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME
  unset LD_LIBRARY_PATH
  export PATH=/home/ttuser/tt-bio-dev/env/bin:$PATH
  rm -rf "$OUTD/prof_base"
  timeout 1800 $PYW -m tracy -r --no-op-info-cache --op-support-count 60000 -o "$OUTD/prof_base" -- \
    perf/bzx_d3/step_census.py --mode profile --reps 3 --warm-steps 4 --recycles 0 --out "$OUTD/prof_base.json" )
echo "prof rc=$? $(date -u +%FT%TZ) free=$(df -BG --output=avail /home/ttuser | tail -1)"
env PYTHONPATH=$WT $PYW perf/bzx_d3/step_report.py "$OUTD/prof_base" --reps 3 --out "$OUTD/split_base.json" \
  > "$OUTD/split_base.txt" 2>&1
echo "report rc=$? $(date -u +%FT%TZ)"
cat "$OUTD/split_base.txt"
