#!/usr/bin/env bash
# bxf-of3: keep the MSA depth-chunk list on the device when the part has room for it.
#
# Parking is the biggest single term in the MSA module at real alignment depth, and it is pure
# movement: with the chunks on the host, OuterProductMean uploads every chunk for its read, the
# update uploads each one again and writes it back down, so one block moves the whole of `m`
# across the host link three times -- four blocks, every recycle, at 45-124 GB/s where an add in
# the same fold reaches 432. `OF3_MSA_RESIDENT=1` holds the list on the device when it fits the
# part's budget (1/16 of DRAM: 2 GiB on Blackhole; a 512-token alignment 10269 rows deep is
# 673 MB and fits, the 1536-token x 14191-row case that forced parking is 2.79 GB and still parks).
#
# The model is identical either way, so the arm is graded first on being BIT-EXACT, then on time.
# A/B/B/A, one process per leg, same card, same cache.
set -u
CARD=${CARD:-1}
WT=/home/ttuser/.coworker/wt/bxf-of3
O=$WT/artifacts/bxf-of3/msares1219
TARGET=${TARGET:-28VJ_512}
MODE=${MODE:-fast}
PY=/home/ttuser/tt-bio-dev/env/bin/python3
mkdir -p "$O"
L=$O/msares.log
exec 9>/tmp/bxf-of3-msares.lock
flock -n 9 || { echo "another copy holds this lane"; exit 0; }

export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=
export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
export TT_METAL_CACHE=$O/.cache

f=""; [ "$MODE" = fast ] && f=--fast
leg() {  # <tag A|B> <pass>
  # One name per `local`: bash does not guarantee an earlier assignment in the same `local` is
  # visible to a later one, and under `set -u` that reads as an unbound variable rather than as
  # an empty string -- which is how the 06:22Z launch died one line into its first leg.
  local arm=$1
  local n=$2
  local d=$O/$arm$n
  [ -f "$d/solo.json" ] && return 0
  local res=0
  [ "$arm" = B ] && res=1
  echo "$(date -u +%FT%TZ) start $arm$n resident=$res load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
  OF3_MSA_RESIDENT=$res timeout 3600 "$PY" "$WT/perf/bxf_of3/of3_solo_fold.py" \
    --tree "$WT" --data /home/ttuser/spd-data --targets "$TARGET" $f --outdir "$d" \
    >> "$O/$arm$n.out" 2>&1
  echo "$(date -u +%FT%TZ) end $arm$n rc=$? wall=$("$PY" -c "
import json,sys
try: print(json.load(open('$d/solo.json'))['folds'][0]['wall_s_indicative'])
except Exception as e: print('none')
")" >> "$L"
}

echo "$(date -u +%FT%TZ) msares start card=$CARD target=$TARGET mode=$MODE tree=$(git -C "$WT" rev-parse --short HEAD)" >> "$L"
leg A 1; leg B 1; leg B 2; leg A 2

for arm in B1 B2 A2; do
  [ -d "$O/$arm/$TARGET/out" ] && [ -d "$O/A1/$TARGET/out" ] || continue
  PYTHONPATH= "$PY" "$WT/perf/bxf_of3/of3_cifcmp.py" --tree "$WT" \
    --label "$TARGET $MODE: A1 (parked) vs $arm" \
    --a "$O/A1/$TARGET/out" --b "$O/$arm/$TARGET/out" --out "$O/cmp-A1-$arm.json" 2>/dev/null \
    | tail -1 >> "$L"
done
echo "$(date -u +%FT%TZ) MSARES LANE DONE" >> "$L"
touch "$O/DONE-msares"
