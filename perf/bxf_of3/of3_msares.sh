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
# Every path is an override, because this lane runs in two places: qb2 card 1 out of the worktree,
# and the idle Galaxy .33 chips out of their own clone. The Galaxy is the one that COUNTS for a
# grade -- law 1219v, the only gradeable wheel in the fleet is the serving one, `_ttnn.so` md5
# 1038d032 -- and qb2's `tt-bio-dev/env` is the fleet's only stock wheel.
CARD=${CARD:-1}
WT=${WT:-/home/ttuser/.coworker/wt/bxf-of3}
O=${O:-$WT/artifacts/bxf-of3/msares1219}
TARGET=${TARGET:-28VJ_512}
MODE=${MODE:-fast}
DATA=${DATA:-/home/ttuser/spd-data}
PY=${PY:-/home/ttuser/tt-bio-dev/env/bin/python3}
TAG=${TAG:-c$CARD}
mkdir -p "$O"
L=$O/msares-$TAG.log
exec 9>/tmp/bxf-of3-msares-$TAG.lock
flock -n 9 || { echo "another copy holds this lane"; exit 0; }

export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=
export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
export TT_METAL_CACHE=${TT_METAL_CACHE:-$O/.cache-$TAG}

f=""; [ "$MODE" = fast ] && f=--fast
leg() {  # <tag A|B> <pass>
  # One name per `local`: bash does not guarantee an earlier assignment in the same `local` is
  # visible to a later one, and under `set -u` that reads as an unbound variable rather than as
  # an empty string -- which is how the 06:22Z launch died one line into its first leg.
  local arm=$1
  local n=$2
  local d=$O/$TAG-$arm$n
  [ -f "$d/solo.json" ] && return 0
  local res=0
  [ "$arm" = B ] && res=1
  echo "$(date -u +%FT%TZ) start $arm$n resident=$res load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
  OF3_MSA_RESIDENT=$res timeout 3600 "$PY" "$WT/perf/bxf_of3/of3_solo_fold.py" \
    --tree "$WT" --data "$DATA" --targets "$TARGET" $f --outdir "$d" \
    >> "$O/$TAG-$arm$n.out" 2>&1
  echo "$(date -u +%FT%TZ) end $arm$n rc=$? wall=$("$PY" -c "
import json,sys
try: print(json.load(open('$d/solo.json'))['folds'][0]['wall_s_indicative'])
except Exception as e: print('none')
")" >> "$L"
}

TTNND=$("$PY" -c 'import ttnn,os;print(os.path.dirname(ttnn.__file__))' 2>/dev/null)
echo "$(date -u +%FT%TZ) msares start card=$CARD target=$TARGET mode=$MODE tree=$(git -C "$WT" rev-parse --short HEAD) host=$(uname -n) wheel_md5=$(md5sum "$TTNND"/_ttnn*.so 2>/dev/null | head -1 | cut -d' ' -f1)" >> "$L"
leg A 1; leg B 1; leg B 2; leg A 2

for arm in B1 B2 A2; do
  [ -d "$O/$TAG-$arm/$TARGET/out" ] && [ -d "$O/$TAG-A1/$TARGET/out" ] || continue
  PYTHONPATH= "$PY" "$WT/perf/bxf_of3/of3_cifcmp.py" --tree "$WT" \
    --label "$TARGET $MODE on $TAG: A1 (parked) vs $arm" \
    --a "$O/$TAG-A1/$TARGET/out" --b "$O/$TAG-$arm/$TARGET/out" --out "$O/cmp-$TAG-A1-$arm.json" \
    2>/dev/null | tail -1 >> "$L"
done
echo "$(date -u +%FT%TZ) MSARES LANE DONE $TAG" >> "$L"
touch "$O/DONE-msares-$TAG"
