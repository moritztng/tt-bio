#!/usr/bin/env bash
# bxf-of3: does the ttnn BUILD change the structure a user gets on an ordinary solo fold?
#
# 2026-12-19. The batch-vs-solo probe reads 5.4388 A on qb2 and 0.4498 A on the Galaxy, same tree,
# same harness, same seed, each box deterministic to 17 digits. Grid, cache, chip, harness, SHA and
# arch are all closed. The axis left was board type vs ttnn build, and qb2 settles it by itself: it
# carries the Galaxy's wheel too (`spd-bheth/venv`, cp310 `0.68.0+bh.eth2`, `_ttnn.so` md5
# `1038d032`) beside the stock cp312 `0.68.0` (md5 `2c99bf44`). Same board, same card, two builds.
#
# First reading, 05:5xZ: under the Galaxy's build the B=6 fast batch arm PASSES on qb2 card 1
# (0.2399 A, against 5.4388 A under the stock build), and the SOLO folds of the two builds are
# 1.0966 A apart -- over the 0.60 A bar, on a plain single fold. This prices that across modes and
# targets, because a build that moves a solo fold over the bar is a platform defect, not a row.
#
# Width 1 throughout: batching is dead by the 12-19 ruling, and a solo fold is what users get.
set -u
CARD=${CARD:-1}
WT=/home/ttuser/.coworker/wt/bxf-of3
LAND=/home/ttuser/.coworker/wt/bxf-of3-land
O=$WT/artifacts/bxf-of3/${BUILDCUT_TAG:-buildcut1219}
TARGETS=${TARGETS:-"28VJ_512 9DBP_512 9LLG_512"}
P312=/home/ttuser/tt-bio-dev/env/bin/python3
P310=/home/ttuser/spd-bheth/venv/bin/python3
mkdir -p "$O"
L=$O/buildcut.log
exec 9>/tmp/bxf-of3-buildcut.lock
flock -n 9 || { echo "another copy holds this lane"; exit 0; }

# Card 1 is this row's grant. These are structure readings, not timings, so they do not take the
# benchlock; the clock-guard block on this card does not apply to a parity leg.
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=
export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8

leg() {  # <build py312|py310> <mode fast|normal>
  local build=$1 mode=$2 py f d rc
  [ "$build" = py312 ] && py=$P312 || py=$P310
  f=""; [ "$mode" = fast ] && f=--fast
  d=$O/$build-$mode
  [ -f "$d/solo.json" ] && { echo "$(date -u +%FT%TZ) $build-$mode already done" >> "$L"; return 0; }
  # A build keeps its own kernel cache: the two wheels must never read each other's binaries.
  mkdir -p "$d"
  TT_METAL_CACHE=$O/.cache-$build timeout 3600 "$py" "$WT/perf/bxf_of3/of3_solo_fold.py" \
    --tree "$LAND" --data /home/ttuser/spd-data --targets $TARGETS $f --outdir "$d" \
    >> "$O/$build-$mode.out" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) $build-$mode rc=$rc interpreter=$("$py" -V 2>&1)" >> "$L"
}

echo "$(date -u +%FT%TZ) buildcut start card=$CARD targets=$TARGETS load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
for mode in fast normal; do
  for build in py312 py310; do
    leg "$build" "$mode"
  done
done

# Pair the two builds target by target, with the same reader and kabsch the fold probe uses.
for mode in fast normal; do
  for t in $TARGETS; do
    a=$O/py312-$mode/$t/out
    b=$O/py310-$mode/$t/out
    [ -d "$a" ] && [ -d "$b" ] || continue
    PYTHONPATH= "$P312" "$WT/perf/bxf_of3/of3_cifcmp.py" --tree "$LAND" \
      --label "solo $t $mode: ttnn cp312 stock vs cp310 +bh.eth2, qb2 card $CARD" \
      --a "$a" --b "$b" --out "$O/cmp-$mode-$t.json" 2>/dev/null | tail -1 >> "$L"
  done
done
echo "$(date -u +%FT%TZ) BUILDCUT LANE DONE" >> "$L"
touch "$O/DONE-buildcut"
