#!/bin/bash
# spd-census-lane: one profiled warm fold of a gapboard cell on one Wormhole Galaxy chip, run as a pool job (pool.sh
# sets CHIP; the chip flock is taken here). Device time per op comes from census.py on the box's Tracy build
# (v0.68.0); host idle is the gapboard's plain warm wall of the same tree minus this device total.
# usage: lane_pool.sh OUT MODEL ARM SAMPLES SEED INPUT   INPUT = page (the cdk2x2_512 page fixture with its a3m) or a
# ~/spd-data input name (c730).  env: TREE (engine tree, default the gapboard's m2209df0a1)
set -u
OUT=$1 MODEL=$2 ARM=$3 SAMPLES=$4 SEED=$5 INPUT=$6
LANE=$(cd "$(dirname "$0")/../.." && pwd)
TREE=${TREE:-$HOME/spd/spd-orchestrator/trees/m2209df0a1}; B=$HOME/spd/spd-census
mkdir -p "$OUT"; say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
exec 9> "$HOME/spd/locks/chip$CHIP.lock"; flock -w 600 9 || { say "flock busy"; exit 3; }
if [ "$INPUT" = page ]; then
  FX=$TREE/perf/size512/fixtures
  sed "s#^\(\s*\)id: A\$#&\n\1msa: $FX/cdk2x2_512.a3m#" $FX/cdk2x2_512.yaml > $OUT/cdk2x2_512.yaml
  IN=(--job $OUT/cdk2x2_512.yaml)
else
  IN=(--input $INPUT)
fi
say "start $(hostname) chip $CHIP tree $(cat $TREE/TREE_SHA 2>/dev/null) model $MODEL arm $ARM samples $SAMPLES seed $SEED input $INPUT"
R=$OUT/census
( export TT_METAL_HOME=$B/tt-metal TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_HOLDER=spd-census-lane TT_BIO_LEASE_DIR=$OUT/leases
  export PYTHONPATH=$TREE:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME
  export LD_LIBRARY_PATH=$TT_METAL_HOME/build_Release/lib:$B/syslib TT_METAL_LOGS_PATH=$OUT/tt-logs
  export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 \
         TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1
  export TT_METAL_PROFILER_DIR=$OUT/profiler TT_METAL_CACHE=$OUT/cache XDG_CACHE_HOME=$OUT/xdg
  mkdir -p $OUT/leases
  timeout -s TERM 9100 timeout -s INT 9000 python $LANE/perf/spd_census/census.py --out $R --chip $CHIP \
    --model $MODEL --arm $ARM --samples $SAMPLES --seed $SEED "${IN[@]}" ) > $OUT/census.log 2>&1
rc=$?
PYTHONPATH=$TREE python $LANE/perf/spd_census/analyze.py $R full $B/roof_wh.json 0 0 $OUT/an > $OUT/an.log 2>&1
say "census rc=$rc analyze rc=$?"
rm -rf $OUT/cache $OUT/xdg $OUT/profiler
say DONE
