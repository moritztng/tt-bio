#!/bin/bash
# bzx-trunk-roof chain1: per-module device profile + synced walls of one trunk PairformerLayer at 512
WT=/home/ttuser/.coworker/wt/bzx-trunk-roof
cd $WT
OUTD=$WT/perf/bzx_roof/out; mkdir -p $OUTD
PYW=/home/ttuser/tt-bio-dev/env/bin/python3
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-trunk-roof
STACK=trimul_t1,ws_l1dest
prof() {  # tag levers
  ( export TT_METAL_HOME=/home/ttuser/tt-metal-b2z
    export PYTHONPATH=$WT:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME
    unset LD_LIBRARY_PATH
    export PATH=/home/ttuser/tt-bio-dev/env/bin:$PATH
    rm -rf $OUTD/prof_$1
    timeout 1800 $PYW -m tracy -r --no-op-info-cache --op-support-count 20000 -o $OUTD/prof_$1 -- \
      perf/bzx_roof/roof_census.py --mode profile --reps 3 --add-levers="$2" --out $OUTD/prof_$1.json )
  echo "prof $1 rc=$? $(date -u +%FT%TZ)"
}
wall() {
  ~/.coworker/scripts/benchlock.sh worker:bzx-trunk-roof -- timeout 1200 env PYTHONPATH=$WT $PYW \
    perf/bzx_roof/roof_census.py --mode wall --reps 5 --add-levers="$2" --out $OUTD/wall_$1.json
  echo "wall $1 rc=$? $(date -u +%FT%TZ)"
}
echo "start $(date -u +%FT%TZ)"
prof base ""
prof stack $STACK
wall base ""
wall stack $STACK
echo "chain1 done $(date -u +%FT%TZ)"
