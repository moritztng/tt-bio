#!/bin/bash
# dfd-perf Wormhole leg on tt-bio main 16cfb61586 (D-dfd-orch-137): the resident rollout has no arch gate,
# so Wormhole takes it by default (gemm form). Device tests, per-block loop grade, SE(3) stepped + resident,
# and two seeded docks to compare against the Blackhole poses. SPD pool job (CHIP=<umd> bash <job>).
# mem: 32
# threads: 8
set -u
TREE=tree-16cfb6158
D=$HOME/scratch/dfd-wh; OUT=$D/out/$(date -u +%m%dT%H%MZ)-c$CHIP-perfleg; mkdir -p "$OUT"
. ~/japanfold/env.sh > /dev/null 2>&1
cd $D/$TREE
export PYTHONPATH=$PWD:$D/pylib TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP \
       TT_BIO_LEASE_HOLDER="borrow dfd-perf" TT_BIO_LEASE_DIR=$HOME/spd/spd-galaxy/leases \
       TT_METAL_CACHE=$D/cache-$CHIP DFD_CKPT=$D/ckpt/extracted DIFFDOCK_MODELS=$D/ckpt/extracted \
       DFD_PB=$D/pb/posebusters_benchmark_set OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p "$TT_BIO_LEASE_DIR" "$TT_METAL_CACHE"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
exec 9> ~/spd/locks/chip$CHIP.lock
flock -w 900 9 || { say "flock busy"; exit 3; }
PY=~/japanfold/venv/bin/python
G=scripts/diffdock_port; FX=$D/fx_8G43.pt
( while :; do echo "$(date -u +%FT%TZ) $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | uniq -c | tr '\n' ' ') load $(cut -d' ' -f1 /proc/loadavg)"; sleep 10; done ) > "$OUT/aiclk.log" 2>/dev/null &
clk=$!; trap 'kill $clk 2>/dev/null' EXIT
say "start chip $CHIP tree $TREE sha $(cat SHA)"
timeout -s INT 1800 $PY -m pytest -q -rs -p no:cacheprovider tests/test_diffdock_wormhole.py \
  tests/test_diffdock_device_resident.py tests/test_diffdock_trace.py tests/test_diffdock_confidence_device.py \
  tests/test_diffdock_static_net.py --durations=15 --junitxml "$OUT/pytest.xml" > "$OUT/pytest.log" 2>&1
say "pytest rc=$?"
timeout -s INT 600 $PY $G/device_loop_grade.py --out "$OUT/loop_grade.json" > "$OUT/loop_grade.log" 2>&1
say "loop_grade rc=$?"
timeout -s INT 1500 $PY $G/device_pose_grade.py equiv --fixture $FX --net gemm --form stepped --seeds 4 \
  --steps 0 9 18 --out "$OUT/eq_stepped.json" > "$OUT/eq_stepped.log" 2>&1
say "eq_stepped rc=$?"
timeout -s INT 1500 $PY $G/device_pose_grade.py equiv --fixture $FX --net gemm --form resident --seeds 4 \
  --steps 0 9 18 --stepped-ref "$OUT/eq_stepped.json" --out "$OUT/eq_resident.json" > "$OUT/eq_resident.log" 2>&1
say "eq_resident rc=$?"
timeout -s INT 1800 $PY $G/pose_eval.py worker --out "$OUT/dock" --seed 42 --device tt --edge-tp auto \
  --complexes 6M2B_EZO,7A9H_TPP > "$OUT/dock.log" 2>&1
say "dock rc=$? files $(ls $OUT/dock/*/rank1.sdf 2>/dev/null | wc -l)"
say "end"
