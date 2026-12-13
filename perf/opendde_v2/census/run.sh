#!/bin/bash
# OpenDDE v2 census on one BH chip: the frozen 256/512 inputs, 10 cycles / 200 steps / 5 samples, OpenDDE v2 and the v1
# control. Phase A: unprofiled warm walls through the fair harness (perf/mol1/fair/run.py, 1 cold + 2 warm rounds).
# Phase B: one profiled fold each through perf/spd_census/census.py, read by perf/spd_census/analyze.py. METAL is a
# Tracy build of the serving tt-metal compiled against THIS box's python: ~/spd/spd-census was built for a Galaxy's
# python3.10 and segfaults importing _ttnn under qb2's 3.12 (rc=139 in 4 s), so the qb2 default is ~/tt-metal-b2z.
# usage: run.sh CHIP OUT INPUTS_DIR [PHASES]   (PHASES default "A B"; outputs stay under ~/conf/opendde-v2, 700)
set -u
CHIP=$1; OUT=$2; INP=$3; PHASES=${4:-A B}
TREE=$(cd "$(dirname "$0")/../../.." && pwd)
PY=${PY:-$HOME/tt-bio-dev/env/bin/python}
CKPT=${OPENDDE_V2_CKPT:-$HOME/conf/opendde-v2/drop/opendde_v2_rc_bf16.pt}
B=${B:-$HOME/spd/spd-census}; METAL=${METAL:-$HOME/tt-metal-b2z}
SIZES=${SIZES:-"512:k512_9fm7.json 256:k256_5sak.json"}
ARMS=${ARMS:-"opendde-v2 v1"}
umask 077; mkdir -p "$OUT"
say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=${TT_BIO_LEASE_HOLDER:-worker:opendde-v2-census}
exec 9> "$HOME/spd/locks/chip$CHIP.lock"
flock -w 900 9 || say "chip$CHIP.lock busy after 900 s, running on the card grant anyway"
say "start chip $CHIP tree $TREE head $(git -C "$TREE" rev-parse --short HEAD) phases $PHASES"
cd "$INP"
for ph in $PHASES; do for sz in $SIZES; do for arm in $ARMS; do
  S=${sz%%:*}; J=${sz#*:}
  if [ $arm = opendde-v2 ]; then export OPENDDE_CKPT=$CKPT; else unset OPENDDE_CKPT; fi
  if [ $ph = A ]; then
    mkdir -p "$OUT/A-$arm-$S/msa"  # cache-only: the job file's frozen MSAs are the source, never a search
    say "A $arm $S start load $(cut -d" " -f1-3 /proc/loadavg)"
    PYTHONPATH=$TREE timeout 5400 "$PY" "$TREE/perf/mol1/fair/run.py" --input "$J" --chips $CHIP --part dev \
      --out "$OUT/A-$arm-$S" --model opendde --arm "census-$arm" --rounds 2 --size $S \
      --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 --cli-extra --diffusion_samples 5 --msa_cache_only --msa_dir "$OUT/A-$arm-$S/msa" \
      > "$OUT/A-$arm-$S.log" 2>&1
  else
    say "B $arm $S start load $(cut -d" " -f1-3 /proc/loadavg)"
    R=$OUT/B-$arm-$S; mkdir -p "$R/cache"
    ( export TT_METAL_HOME=$METAL
      export PYTHONPATH=$TREE:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME
      export LD_LIBRARY_PATH=$TT_METAL_HOME/build_Release/lib:$B/syslib TT_METAL_LOGS_PATH=$R/tt-logs
      export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 \
             TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1
      export TT_METAL_PROFILER_DIR=$R/profiler TT_METAL_CACHE=$R/cache XDG_CACHE_HOME=$R/xdg
      timeout -s TERM 14500 timeout -s INT 14400 "$PY" "$TREE/perf/spd_census/census.py" --out "$R/census" \
        --chip $CHIP --model opendde --job "$J" --samples 5 --folds warm:1:2,full:-:- ) > "$OUT/B-$arm-$S.log" 2>&1
  fi
  say "$ph $arm $S rc=$?"
done; done; done
say DONE
