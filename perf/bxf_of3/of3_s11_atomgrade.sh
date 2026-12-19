#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: the s11 grade for the ATOM ARM ALONE, which is what the land branch still owes.
#
# The s11 leg that crashed on 9W89 carried the atom stack AND the MSA row bucket; s512 passed in both
# modes for the full stack, but s11 has never been read for the arm being proposed. Two arms, the
# native 11-set, four seeds, one chip per (seed, mode) so the twelve idle chips do the work in one pass.
# Accuracy only: the Galaxy is loaded and no number here is a timing claim.
#
# Usage: of3_s11_atomgrade.sh <chip> <seed> <fast|normal>
set -u
CHIP=${1:?chip} SEED=${2:?seed} MODE=${3:?fast|normal}
WT=/home/ttuser/bxf/bxf-of3-land
PY=/home/ttuser/bzg/env/bin/python3
OUT=/home/ttuser/bxf/bxf-of3/artifacts/bxf-of3/s11atomgrade/c$CHIP-$MODE-s$SEED
L=$OUT/lane.log
S11="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ"
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export PYTHONPATH=$WT TT_METAL_CACHE=$WT/.metal-cache-c$CHIP
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$WT" || exit 3
F=""; [ "$MODE" = fast ] && F=":fast"
arm() {  # <tag> <env assignments...>
  local tag=$1; shift
  local rc n
  echo "$(date -u +%FT%TZ) start $tag seed=$SEED load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
  env "$@" timeout 20000 "$PY" "$WT/perf/spd/bench.py" --model openfold3 --out "$OUT/$tag" \
      --chip "$CHIP" --arm "$tag$F" --inputs "$S11" --seed "$SEED" --warm 0 \
      --data /home/ttuser/bxf/spd-data > "$OUT/$tag.log" 2>&1
  rc=$?
  n=$(grep -c '"ev": "rep"' "$OUT/$tag.log" 2>/dev/null || echo 0)
  echo "$(date -u +%FT%TZ) end $tag rc=$rc reps=$n" >> "$L"
}
arm base OF3_UNUSED=0
arm atom OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
echo "$(date -u +%FT%TZ) LANE DONE" >> "$L"
