#!/bin/bash
# Interim OpenDDE v2 grade on qb2: gpu vs gpu_self self-test plus whatever tt_bh cases have landed.
# Pinned to 4 cores at nice 19: OST spawns 64 threads and qb2 carries live perf rows whose AICLK a CPU flood clamps.
set -uo pipefail
Q=$HOME/conf/opendde-v2/quality; P=/home/ttuser/.coworker/wt/opendde-v2-quality/perf/opendde_v2/quality
out=${1:-$Q/grade/interim}; mkdir -p "$out"
# WH tier B folds run on the .107 pool; a copy synced to qb2 is graded too when present.
WH=$Q/wh-copy/ttB_wh; [ -d $WH ] || WH=
python3 $P/interim_arms.py $Q/CASES.json
cd ~/mol1-quality
{ PATH=$PWD/env/fb/bin:$PATH nice -n 19 taskset -c 12-15 env/fb/bin/python $P/kq_grade.py --inputs inputs \
    --cases $Q/CASES.json --work $Q/work --out "$out/QUALITY.json" \
    --arm gpu=$Q/interim_arms/gpu --arm gpu_self=$Q/interim_arms/gpu_self --arm tt_bh=$Q/ttB_bh ${WH:+--arm tt_wh=$WH}
  echo "GRADE-EXIT rc=$?"; } > "$out/grade.log" 2>&1
