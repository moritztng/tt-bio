#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: is the ATOM stack bit-exact on the NATIVE 11-set, and which arm crashes 9W89?
#
# The s11 normal test leg died with an L1 circular-buffer clash on 9W89 (772 tokens) while the shipped
# default folded it; the test arm carried the atom stack AND the MSA row bucket. A crash on a size users
# get today is a hard stop, so the two have to be told apart before either can ship.
#
# Three arms, one fold a target, seed 101, no warm reps: digests decide bit-exactness and the crash
# decides shippability. Timing here is worthless (the Galaxy is loaded); digests and rc are not.
#   base = shipped default      atom = OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8      msa = atom + OF3_MSA_ROW_BUCKET=2048
# Usage: of3_atomdigest_s11.sh <chip> <fast|normal>
set -u
CHIP=${1:?chip} MODE=${2:?fast|normal}
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-of3/atomdigest1219/c$CHIP-$MODE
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
  echo "$(date -u +%FT%TZ) start $tag load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
  env "$@" timeout 9000 "$PY" "$WT/perf/spd/bench.py" --model openfold3 --out "$OUT/$tag" \
      --chip "$CHIP" --arm "$tag$F" --inputs "$S11" --seed 101 --warm 0 \
      --data /home/ttuser/bxf/spd-data > "$OUT/$tag.log" 2>&1
  rc=$?
  n=$(grep -c '"ev": "rep"' "$OUT/$tag.log" 2>/dev/null || echo 0)
  echo "$(date -u +%FT%TZ) end $tag rc=$rc reps=$n" >> "$L"
}
arm base OF3_UNUSED=0
arm atom OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8
arm msa  OF3_ATOM_PAD_NP=1 OF3_ATOM_BUCKET=8 OF3_MSA_ROW_BUCKET=2048
echo "$(date -u +%FT%TZ) LANE DONE" >> "$L"
