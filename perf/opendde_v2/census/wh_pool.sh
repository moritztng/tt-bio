#!/bin/bash
# OpenDDE v2 census on one Wormhole Galaxy chip, run as a pool job (pool.sh sets CHIP and takes the chip's flock).
# Phase A: unprofiled warm walls through the fair harness (1 cold + 2 warm, AICLK sampled during each round).
# Phase B: one profiled fold per size through perf/spd_census/census.py with the box's Tracy build (v0.68.0, the serving
# wheel, built for the Galaxies' python 3.10), then analyze.py on the WH roofline and families.py.
# Phase L: one unprofiled fold per size in SIZES_L (e.g. 1024), no census.
# usage: wh_pool.sh OUT [PHASES]   env: K (kit dir: checkpoint, ccd_table.npz, inputs/, fw), INP, SIZES, SIZES_L, ARM_ENV,
#   CLI_EXTRA (extra `tt-bio predict` flags for phases A and L, e.g. "--trace")
set -u
OUT=$1; PHASES=${2:-A B}
TREE=$(cd "$(dirname "$0")/../../.." && pwd)
K=${K:-$HOME/conf/opendde-v2/fair-tt}; CKPT=$K/opendde_v2_rc_bf16.pt; INP=${INP:-$K/inputs}
B=${B:-$HOME/spd/spd-census}; ROOF=${ROOF:-$B/roof_wh.json}
SIZES=${SIZES:-"256:k256_5sak.json 512:k512_9fm7.json"}; SIZES_L=${SIZES_L:-}
WORK=recycling_steps=10,sampling_steps=200,diffusion_samples=5
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
umask 077; mkdir -p "$OUT"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_HOLDER=${TT_BIO_LEASE_HOLDER:-opendde-v2-whgap} TT_BIO_OPENDDE_V2_CONFORMERS=$K/ccd_table.npz
[ -n "${ARM_ENV:-}" ] && export $ARM_ENV
fw=$(cat $K/fw 2>/dev/null || echo unknown)
say "start $(hostname) chip $CHIP tree $(cat $TREE/REVISION 2>/dev/null) phases $PHASES arm_env ${ARM_ENV:-none} cli_extra ${CLI_EXTRA:-none}"
cd $INP || exit 3
fair(){  # fair(size, job, outdir, rounds)
  PYTHONPATH=$TREE timeout 7000 python $TREE/perf/mol1/fair/run.py --model opendde-v2 --input $2 --size $1 --chips $CHIP \
    --part dev --out $3 --rounds $4 --max-attempts $(($4 + 1)) --firmware $fw --checkpoint $CKPT --frozen-msa \
    --arm "${ARM:-whgap}" --work $WORK ${CLI_EXTRA:+--cli-extra $CLI_EXTRA} > $3.log 2>&1
}
for ph in $PHASES; do
  if [ $ph = L ]; then sz_list=$SIZES_L; else sz_list=$SIZES; fi
  for sz in $sz_list; do
    S=${sz%%:*}; J=${sz#*:}
    say "$ph $S start load $(cut -d' ' -f1-3 /proc/loadavg)"
    case $ph in
      A) fair $S $J $OUT/A-$S 2 ;;
      L) fair $S $J $OUT/L-$S 1 ;;
      B) R=$OUT/B-$S; mkdir -p $R
         ( export TT_METAL_HOME=$B/tt-metal
           export PYTHONPATH=$TREE:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME
           export LD_LIBRARY_PATH=$TT_METAL_HOME/build_Release/lib:$B/syslib TT_METAL_LOGS_PATH=$R/tt-logs
           export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 \
                  TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1
           export TT_METAL_PROFILER_DIR=$R/profiler TT_METAL_CACHE=$R/cache XDG_CACHE_HOME=$R/xdg
           timeout -s TERM 9100 timeout -s INT 9000 python $TREE/perf/spd_census/census.py --out $R/census --chip $CHIP \
             --model opendde-v2 --checkpoint $CKPT --job $J --samples 5 --folds warm:1:2,full:-:- ) > $R.log 2>&1
         rc=$?
         PYTHONPATH=$TREE python $TREE/perf/spd_census/analyze.py $R/census full $ROOF 0 0 $OUT/an-$S > $OUT/an-$S.log 2>&1
         say "B $S census rc=$rc analyze rc=$?"
         rm -rf $R/cache $R/xdg $R/profiler ;;
    esac
    say "$ph $S end rc=$?"
  done
done
if [[ " $PHASES " == *" B "* ]]; then
  spec=""; for sz in $SIZES; do S=${sz%%:*}; spec="$spec k$S=$OUT/an-$S:$OUT/B-$S/census:$OUT/A-$S/runs.jsonl"; done
  python $TREE/perf/opendde_v2/census/families.py $OUT/families.json $spec > $OUT/families.log 2>&1; say "families rc=$?"
fi
say DONE
