#!/bin/bash
# wc-c256 S8 window (D-wc-157): compile smoke (512 zt path, 256 wmc path: cold fold each, rc + finite coords + AICLK),
# then one profiled census fold at 256 (census256's protocol: warm:1:2 then the full fold). Attribution only, no wall.
# usage: s8.sh CARD TREE OUT. Waits on the orchestrator's booking fleet-opendde-v2-wc-c256-s8 (book.py add, never take).
set -u
C=$1; T=$2; OUT=$3; OWNER=fleet-opendde-v2-wc-c256-s8; BOOK="python3 $HOME/spd/feed/book.py"
INP=$HOME/conf/opendde-v2/fairgpu/inputs/inputs; PY=$HOME/tt-bio-dev/env/bin/python; METAL=$HOME/tt-metal-b2z
umask 077; mkdir -p "$OUT"; say(){ echo "$(date -u +%FT%TZ) $*" >> "$OUT/run.log"; }
say "waiter pid $$ card $C tree $T"
while :; do
  st=$($BOOK add $OWNER $C 1800 --note "wc-c256 S8 compile smoke 256+512 + 256 census (D-wc-157)" | awk '{print $1}')
  [ -n "$st" ] && [ "$st" -le "$(date +%s)" ] && ! $BOOK active $C --except $OWNER >/dev/null \
    && ! fuser /dev/tenstorrent/$C >/dev/null 2>&1 && break
  sleep 60
done
exec 8> "$HOME/spd_qb2_chip$C.lock"; flock -w 600 8 || { say "chip lock busy"; $BOOK rm $OWNER; exit 75; }
export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:opendde-v2-wc-c256
export OPENDDE_CKPT=$HOME/conf/opendde-v2/drop/opendde_v2_rc_bf16.pt
( while sleep 10; do echo "$(date -u +%T) $(cat /sys/class/tenstorrent/tenstorrent!$C/tt_aiclk 2>/dev/null)"; done ) > "$OUT/aiclk.log" 2>&1 &
AP=$!
cd "$INP" || exit 1
for spec in 512:k512_9fm7.json 256:k256_5sak.json; do
  S=${spec%%:*}; J=${spec#*:}; R=$OUT/smoke-$S; mkdir -p "$R/msa"
  say "smoke $S start load $(cut -d' ' -f1-3 /proc/loadavg)"
  PYTHONPATH=$T timeout 1200 "$PY" "$T/perf/mol1/fair/run.py" --input "$J" --chips $C --part dev --out "$R" \
    --model opendde --arm s8smoke --rounds 0 --size $S --work recycling_steps=10,sampling_steps=200,diffusion_samples=5 \
    --cli-extra --diffusion_samples 5 --msa_cache_only --msa_dir "$R/msa" > "$R.log" 2>&1
  say "smoke $S rc=$? $(grep -o '"finite": [a-z]*' "$R/runs.jsonl" 2>/dev/null | tr '\n' ' ')"
done
R=$OUT/census-256; mkdir -p "$R/cache"; say "census 256 start"
( export TT_METAL_HOME=$METAL PYTHONPATH=$T:$METAL/ttnn:$METAL/tools:$METAL
  export LD_LIBRARY_PATH=$METAL/build_Release/lib:$HOME/spd/spd-census/syslib TT_METAL_LOGS_PATH=$R/tt-logs
  export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 \
         TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1
  export TT_METAL_PROFILER_DIR=$R/profiler TT_METAL_CACHE=$R/cache XDG_CACHE_HOME=$R/xdg
  timeout -s TERM 1500 timeout -s INT 1440 $PY $T/perf/spd_census/census.py --out $R/census \
    --chip $C --model opendde --job k256_5sak.json --samples 5 --folds warm:1:2,full:-:- ) > "$R.log" 2>&1
say "census 256 rc=$?"
kill $AP; $BOOK rm $OWNER >/dev/null 2>&1; say DONE
