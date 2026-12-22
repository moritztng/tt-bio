#!/usr/bin/env bash
set -euo pipefail
CHIP="${1:?chip}"
OUT="${2:?out_dir}"
WD="/home/ttuser/bxf/bxf-mol1-3x"
PY="/home/ttuser/bzg/env/bin/python3"
export TT_BIO_CACHE="/home/ttuser/bzg/cache"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export TT_VISIBLE_DEVICES="$CHIP"
mkdir -p "$OUT"
cd "$WD"

echo "=== CANARY BASE START $(date -u +%FT%TZ) chip=$CHIP ==="
timeout 900 "$PY" perf/spd/bench.py \
  --model mol1 --chip "$CHIP" --data /home/ttuser/bzg/spd-data \
  --inputs 9W8A,9TY2,9HL2,9DBP --recycles 4 --samples 1 --warm 2 --seed 101 --share 2 \
  --arm base_fast:fast --out "$OUT/base"

echo "=== CANARY CAND START $(date -u +%FT%TZ) chip=$CHIP ==="
timeout 900 "$PY" perf/spd/bench.py \
  --model mol1 --chip "$CHIP" --data /home/ttuser/bzg/spd-data \
  --inputs 9W8A,9TY2,9HL2,9DBP --recycles 4 --samples 1 --warm 2 --seed 101 --share 2 \
  --arm cand_talnb8:fast:L=+triatt_ln_b8,+triatt_ln_b8g,+dit_fc12g_fpu,+trimul_t1_lut2z,+trimul_sig_lut2 \
  --out "$OUT/cand"

echo "=== CANARY GRADE START $(date -u +%FT%TZ) ==="
"$PY" perf/spd/grade.py "$OUT/base" "$OUT/cand" \
  --base base_fast --test cand_talnb8 --mode fast --min-seeds 3 \
  --data /home/ttuser/bzg/spd-data --out "$OUT/grade_canary.json"
echo "=== CANARY DONE $(date -u +%FT%TZ) ==="
