#!/bin/bash
# bzg-power-floor on .33: guarded, detached sequence of floor.py runs on one chip.
#   run.sh NAME CHIP floor        the floor split + firmware/dispatch knob arms (~15 min)
#   run.sh NAME CHIP abba NOPS    B=8 cfcb_512 ABBA, 4 pairs, main vs main + fw_idle_backoff(NOPS)
# Pod guard at launch and every 5 min (foreign use -> SIGINT the job within 60 s). Only tt-smi -r on CHIP.
set -u
P=/home/ttuser/bzg/bzg-power-floor
G=/home/ttuser/bzg/census/guard.sh
NAME=$1; CHIP=$2; WHAT=$3; NOPS=${4:-32}
O=$P/out; mkdir -p "$O"; L=$O/$NAME.log; S=$O/$NAME.status
g=$(bash "$G") || { echo "refused: $g" > "$S"; exit 3; }
export PATH=/home/ttuser/bzg/env/bin:$PATH TT_VISIBLE_DEVICES=$CHIP
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache XDG_CACHE_HOME=$P/xdg
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=$P/tt-bio
cd $P/tt-bio
NODE=$(python -c "from tt_bio.runtime import umd_index_to_dev_node as f; print(f()[$CHIP])")
CORES="$CHIP,$((CHIP + 32))"
# the bare arm opens ttnn without tt_bio, so give every arm the descriptor tt_bio's own open would set
MGD=$(python -c "from tt_bio.main import ensure_p300_mesh_descriptor as f; e={}; f(e); print(e.get('TT_MESH_GRAPH_DESC_PATH', ''))")
[ -n "$MGD" ] && export TT_MESH_GRAPH_DESC_PATH=$MGD
echo "start $(date -u +%FT%TZ) chip=$CHIP node=$NODE what=$WHAT nops=$NOPS mgd=${MGD:-none} git=$(cat REV)" > "$S"
F="python perf/bzg_power_floor/floor.py --node $NODE"
arm() {  # arm LABEL ENV... -- ARGS...
  local lab=$1; shift; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  echo "arm $lab $(date -u +%FT%TZ)" >> "$S"
  env TT_METAL_CACHE=$O/mc-$lab "${e[@]}" flock -w 900 "/tmp/bzg-chip-$CHIP.lock" taskset -c "$CORES" \
    timeout 1800 $F --label "$lab" --out "$O/$NAME.$lab.json" "$@" >> "$L" 2>&1 < /dev/null
  echo "  rc=$? $(date -u +%FT%TZ)" >> "$S"
}
job() {
  env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r "$CHIP" >> "$L" 2>&1 || true
  if [ "$WHAT" = floor ]; then
    arm closed0 -- --mode floor --arm closed --secs 30
    arm bare -- --mode floor --arm bare
    arm closed1 -- --mode floor --arm closed --secs 30
    arm slowdisp TT_METAL_SLOW_DISPATCH_MODE=1 -- --mode floor --arm bare
    arm jitfw TT_METAL_DISABLE_PRECOMPILED_FW=1 -- --mode floor --arm bare
    arm fw0 -- --mode floor --arm fw --nops 0
    arm fw32 -- --mode floor --arm fw --nops 32
    arm fw256 -- --mode floor --arm fw --nops 256
    arm ttbio -- --mode floor --arm ttbio
    arm warm -- --mode floor --arm warm
    arm warmfw -- --mode floor --arm warm --nops "$NOPS"
    arm closed2 -- --mode floor --arm closed --secs 30
  else
    timeout 7200 python perf/bzg_power_floor/floor.py --mode abba --chip "$CHIP" --cores "$CORES" --nops "$NOPS" \
      --out "$O/$NAME.json" >> "$L" 2>&1 < /dev/null
    echo "abba rc=$? $(date -u +%FT%TZ)" >> "$S"
  fi
}
setsid bash -c "$(declare -f arm job); $(declare -p P G NAME CHIP WHAT NOPS O L S F CORES); job" < /dev/null > /dev/null 2>&1 &
J=$!; echo "pid $J" >> "$S"
while kill -0 "$J" 2>/dev/null; do
  for _ in $(seq 60); do sleep 5; kill -0 "$J" 2>/dev/null || break; done
  kill -0 "$J" 2>/dev/null || break
  g=$(bash "$G") || { kill -INT -"$J"; sleep 20; kill -9 -"$J"; echo "killed-foreign $(date -u +%FT%TZ) $g" >> "$S"; exit 4; }
done
echo "end $(date -u +%FT%TZ)" >> "$S"
