#!/bin/bash
# dfd-perf Wormhole leg 5: three complexes Blackhole docks under 1 A, resident then stepped on one chip. Was A/B: the same two docks with the resident rollout switched off (stepped form only). Was: second half on tt-bio main 16cfb61586 (D-dfd-orch-137): the first job could not see
# the DiffDock weights, so the traced-rollout test skipped and the docks did not start. Same tree, weights
# under BOLTZ_CACHE. SPD pool job (CHIP=<umd> bash <job>).
# mem: 32
# threads: 8
set -u
TREE=tree-16cfb6158
D=$HOME/scratch/dfd-wh; OUT=$D/out/$(date -u +%m%dT%H%MZ)-c$CHIP-perfleg5-easy; mkdir -p "$OUT"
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
timeout -s INT 2400 $PY $G/pose_eval.py worker --out "$OUT/dock_resident" --seed 42 --device tt --edge-tp auto \
  --complexes 8EX2_Q2Q,7P2I_MFU,8BOM_QU6 > "$OUT/dock_resident.log" 2>&1
say "dock_resident rc=$? files $(ls $OUT/dock_resident/*/rank1.sdf 2>/dev/null | wc -l)"
timeout -s INT 2400 $PY -c "import sys,runpy,tt_bio.diffdock.device as d; d.DeviceScoreNetwork.rollout=None; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" $G/pose_eval.py worker --out "$OUT/dock_stepped" --seed 42 --device tt --edge-tp auto \
  --complexes 8EX2_Q2Q,7P2I_MFU,8BOM_QU6 > "$OUT/dock_stepped.log" 2>&1
say "dock_stepped rc=$? files $(ls $OUT/dock_stepped/*/rank1.sdf 2>/dev/null | wc -l)"
say "end"
