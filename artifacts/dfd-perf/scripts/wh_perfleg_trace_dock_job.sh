#!/bin/bash
# dfd-perf Wormhole leg, second half on tt-bio main 16cfb61586 (D-dfd-orch-137): the first job could not see
# the DiffDock weights, so the traced-rollout test skipped and the docks did not start. Same tree, weights
# under BOLTZ_CACHE. SPD pool job (CHIP=<umd> bash <job>).
# mem: 32
# threads: 8
set -u
TREE=tree-16cfb6158
D=$HOME/scratch/dfd-wh; OUT=$D/out/$(date -u +%m%dT%H%MZ)-c$CHIP-perfleg3; mkdir -p "$OUT"
. ~/japanfold/env.sh > /dev/null 2>&1
cd $D/$TREE
export PYTHONPATH=$PWD:$D/pylib TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP \
       TT_BIO_LEASE_HOLDER="borrow dfd-perf" TT_BIO_LEASE_DIR=$HOME/spd/spd-galaxy/leases \
       TT_METAL_CACHE=$D/cache-$CHIP TT_BIO_CACHE=$D/wcache BOLTZ_CACHE=$D/wcache DFD_CKPT=$D/ckpt/extracted DIFFDOCK_MODELS=$D/ckpt/extracted \
       DFD_PB=$D/pb/posebusters_benchmark_set OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p "$TT_BIO_LEASE_DIR" "$TT_METAL_CACHE"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
exec 9> ~/spd/locks/chip$CHIP.lock
flock -w 900 9 || { say "flock busy"; exit 3; }
PY=~/japanfold/venv/bin/python
G=scripts/diffdock_port
( while :; do echo "$(date -u +%FT%TZ) $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | uniq -c | tr "\n" " ") load $(cut -d" " -f1 /proc/loadavg)"; sleep 10; done ) > "$OUT/aiclk.log" 2>/dev/null &
clk=$!; trap "kill $clk 2>/dev/null" EXIT
say "start chip $CHIP tree $TREE sha $(cat SHA)"
timeout -s INT 1800 $PY -m pytest -q -rs -p no:cacheprovider tests/test_diffdock_trace.py \
  --durations=15 --junitxml "$OUT/pytest.xml" > "$OUT/pytest.log" 2>&1
say "pytest_trace rc=$?"
timeout -s INT 2400 $PY $G/pose_eval.py worker --out "$OUT/dock" --seed 42 --device tt --edge-tp auto \
  --complexes 6M2B_EZO,7A9H_TPP > "$OUT/dock.log" 2>&1
say "dock rc=$? files $(ls $OUT/dock/*/rank1.sdf 2>/dev/null | wc -l)"
say "end"
