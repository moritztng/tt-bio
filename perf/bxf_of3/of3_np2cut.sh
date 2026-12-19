#!/usr/bin/env bash
# bxf-of3: inside "the environment", is it the ttnn wheel or numpy/scipy?
#
# 2026-12-19. qb2's two environments fold the same solo target up to 8.81 A apart on one card
# (`of3_buildcut.sh`). They differ by the ttnn wheel (stock cp312 `0.68.0` vs cp310
# `0.68.0+bh.eth2`) AND by numpy 2.5.2 vs 1.26.4 and scipy 1.18.1 vs 1.15.3. numpy sits on the host
# featurisation path, so the wheel is not established as the cause.
#
# This holds the WHEEL fixed and moves the host libs: a private copy of the cp312 env with numpy
# and scipy stepped down to the cp310 env's versions. Downgrading is the safe direction, because an
# extension built against numpy 2 headers keeps its ABI on numpy >= 1.19 while the reverse breaks.
#
#   folds follow the host libs -> numpy/scipy carry it and ttnn is clear
#   folds stay with the wheel  -> the wheel carries it
#
# The shared `tt-bio-dev/env` is every worker's on qb2 and is never modified; this copies it.
set -u
CARD=${CARD:-1}
WT=/home/ttuser/.coworker/wt/bxf-of3
LAND=/home/ttuser/.coworker/wt/bxf-of3-land
O=$WT/artifacts/bxf-of3/buildcut1219
ENV2=/home/ttuser/bxf-of3-env312-np126
SRC=/home/ttuser/tt-bio-dev/env
TARGETS="28VJ_512 9LLG_512"
L=$O/np2cut.log
mkdir -p "$O"
exec 9>/tmp/bxf-of3-np2cut.lock
flock -n 9 || { echo "another copy holds this lane"; exit 0; }

if [ ! -x "$ENV2/bin/python3" ]; then
  echo "$(date -u +%FT%TZ) copying $SRC -> $ENV2 (free $(df -BG --output=avail /home/ttuser | tail -1))" >> "$L"
  rm -rf "$ENV2.part"
  cp -a "$SRC" "$ENV2.part" >> "$L" 2>&1 || { echo "$(date -u +%FT%TZ) copy failed" >> "$L"; exit 4; }
  mv "$ENV2.part" "$ENV2"
fi
P=$ENV2/bin/python3
have=$("$P" -c 'import numpy;print(numpy.__version__)' 2>/dev/null)
if [ "$have" != "1.26.4" ]; then
  echo "$(date -u +%FT%TZ) numpy is $have, installing 1.26.4 + scipy 1.15.3" >> "$L"
  "$P" -m pip install -q --no-input "numpy==1.26.4" "scipy==1.15.3" >> "$L" 2>&1 || {
    echo "$(date -u +%FT%TZ) pip failed, lane stops" >> "$L"; exit 5; }
fi
echo "$(date -u +%FT%TZ) env2 numpy=$("$P" -c 'import numpy;print(numpy.__version__)' 2>&1 | tail -1) scipy=$("$P" -c 'import scipy;print(scipy.__version__)' 2>&1 | tail -1) python=$("$P" -V 2>&1)" >> "$L"

export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=
export OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
for mode in fast normal; do
  d=$O/np126-$mode
  [ -f "$d/solo.json" ] && continue
  f=""; [ "$mode" = fast ] && f=--fast
  TT_METAL_CACHE=$O/.cache-np126 timeout 3600 "$P" "$WT/perf/bxf_of3/of3_solo_fold.py" \
    --tree "$LAND" --data /home/ttuser/spd-data --targets $TARGETS $f --outdir "$d" \
    >> "$O/np126-$mode.out" 2>&1
  echo "$(date -u +%FT%TZ) np126-$mode rc=$?" >> "$L"
done

# Against BOTH sides: which one does the stepped-down host stack agree with?
for mode in fast normal; do
  for t in $TARGETS; do
    for side in py312 py310; do
      a=$O/$side-$mode/$t/out
      b=$O/np126-$mode/$t/out
      [ -d "$a" ] && [ -d "$b" ] || continue
      PYTHONPATH= "$SRC/bin/python3" "$WT/perf/bxf_of3/of3_cifcmp.py" --tree "$LAND" \
        --label "solo $t $mode: $side env vs cp312 wheel + numpy 1.26.4" \
        --a "$a" --b "$b" --out "$O/cmp-np126-$mode-$t-vs-$side.json" 2>/dev/null | tail -1 >> "$L"
    done
  done
done
echo "$(date -u +%FT%TZ) NP2CUT LANE DONE" >> "$L"
touch "$O/DONE-np2cut"
