#!/bin/bash
# bzg-census-main66 step 2: triatt_ln stage attribution at Boltz-2's trunk shape, with the 20 Hz
# board sampler running beside it.  run_tlattr.sh NAME CHIP [TL_ATTR_ARGS...]
# Guard-checked before launch and every 60 s while it runs (CHARTER.md: foreign user -> stop).
set -u
P=${BZG_DIR:-/home/ttuser/bzg/bzg-census-main66}
G=/home/ttuser/bzg/census/guard.sh
NAME=$1; CHIP=$2; shift 2
L=$P/out/$NAME.log; S=$P/out/$NAME.status
g=$(bash "$G") || { echo "refused: $g" > "$S"; exit 3; }
export PATH=/home/ttuser/bzg/env/bin:$PATH TT_VISIBLE_DEVICES=$CHIP
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache TT_METAL_CACHE=$P/metal-cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd $P/tt-bio
NODE=$(python -c "from tt_bio.runtime import umd_index_to_dev_node as f; print(f()[$CHIP])")
echo "start $(date -u +%FT%TZ) chip=$CHIP node=$NODE args=$*" > "$S"
rm -f "$P/out/$NAME.stop"
setsid python perf/bzg_power/powersample.py --nodes "$NODE" --hz 20 \
  --out "$P/out/$NAME.power.tsv" --stop-file "$P/out/$NAME.stop" >> "$L" 2>&1 < /dev/null &
PS=$!
setsid flock -w 900 "/tmp/bzg-chip-$CHIP.lock" taskset -c "$CHIP,$((CHIP + 32))" \
  timeout 3000 python perf/spd_m_protenix/tl_attr.py "$@" >> "$L" 2>&1 < /dev/null &
J=$!; echo "pid $J sampler $PS" >> "$S"
while kill -0 "$J" 2>/dev/null; do
  for _ in $(seq 12); do sleep 5; kill -0 "$J" 2>/dev/null || break; done
  kill -0 "$J" 2>/dev/null || break
  g=$(bash "$G") || { kill -INT -"$J"; sleep 20; kill -9 -"$J"; touch "$P/out/$NAME.stop"
                      echo "killed-foreign $(date -u +%FT%TZ) $g" >> "$S"; exit 4; }
done
wait "$J"; rc=$?
touch "$P/out/$NAME.stop"; sleep 2; kill "$PS" 2>/dev/null
echo "rc=$rc end $(date -u +%FT%TZ)" >> "$S"
