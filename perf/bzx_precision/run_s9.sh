#!/usr/bin/env bash
# Parameterized S9 44-fold BH normal grade runner (set512 | 11set | fb512).
# Usage: run_s9.sh <mode:set512|11set|fb512|fb11set> <card:0|1|2>
set -euo pipefail

MODE="${1:?usage: run_s9.sh <set512|11set|fb512|fb11set> <card>}"
CARD="${2:?usage: run_s9.sh <set512|11set|fb512> <card>}"

WT=/home/ttuser/.coworker/wt/bzx-grade-s9
P=$WT/perf/bzx_precision
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
LOCK=/home/ttuser/spd_qb2_chip${CARD}.lock
FLOCK=$WT/scripts/flock_first.sh

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

case "$MODE" in
  set512)
    RUN="$P/run_s9_512"
    DATA="$P/spd-data-512"
    IN="9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,9LLG_512,28VJ_512,9HL2_512,9DBP_512,9PCQ_512,l512"
    TEST_ARM="s9"
    TEST_SPEC="s9:L=+trimul_t1_fgate+trimul_t1_fgmask+trimul_t1_lut2z+trimul_ln_fused"
    BASE_SPEC="n0"
    GRADE_MD="$P/grade_s9_512.md"
    GRADE_LOG="$P/grade_s9_512.log"
    AA_TXT="$P/grade_s9_512_aa.txt"
    WALLS_TXT="$P/grade_s9_512_walls.txt"
    ;;
  11set)
    RUN="$P/run_s9_11set"
    DATA="/home/ttuser/spd-data"
    IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
    TEST_ARM="s9"
    TEST_SPEC="s9:L=+trimul_t1_fgate+trimul_t1_fgmask+trimul_t1_lut2z+trimul_ln_fused"
    BASE_SPEC="n0"
    GRADE_MD="$P/grade_s9_11set.md"
    GRADE_LOG="$P/grade_s9_11set.log"
    AA_TXT="$P/grade_s9_11set_aa.txt"
    WALLS_TXT="$P/grade_s9_11set_walls.txt"
    ;;
  fb11set)
    RUN="$P/run_s9_fb_11set"
    DATA="/home/ttuser/spd-data"
    IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
    TEST_ARM="fb"
    TEST_SPEC="fb:L=+trimul_t1_fgate+trimul_t1_fgmask+trimul_ln_fused"
    BASE_SPEC="n0"
    GRADE_MD="$P/grade_s9_fb_11set.md"
    GRADE_LOG="$P/grade_s9_fb_11set.log"
    AA_TXT="$P/grade_s9_fb_11set_aa.txt"
    WALLS_TXT="$P/grade_s9_fb_11set_walls.txt"
    ;;
  fb512)
    RUN="$P/run_s9_512"
    DATA="$P/spd-data-512"
    IN="9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,9LLG_512,28VJ_512,9HL2_512,9DBP_512,9PCQ_512,l512"
    TEST_ARM="fb"
    TEST_SPEC="fb:L=+trimul_t1_fgate+trimul_t1_fgmask+trimul_ln_fused"
    BASE_SPEC="n0"
    GRADE_MD="$P/grade_s9_fb_512.md"
    GRADE_LOG="$P/grade_s9_fb_512.log"
    AA_TXT="$P/grade_s9_fb_512_aa.txt"
    WALLS_TXT="$P/grade_s9_fb_512_walls.txt"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    exit 2
    ;;
esac

cd "$WT"
mkdir -p "$RUN"

run_arm() {
  local arm="$1" spec="$2"
  local out="$RUN/$arm/c$CARD"
  if [ -s "$out/done" ]; then
    echo "$(date -u +%FT%TZ) skip $MODE/$arm (done)"
    return 0
  fi
  rm -rf "$out"
  mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start $MODE/$arm card=$CARD"
  "$FLOCK" "$LOCK" env \
    PYTHONPATH="$WT" \
    TT_VISIBLE_DEVICES="$CARD" \
    TT_BIO_LEASE_CARDS="$CARD" \
    TT_BIO_LEASE_HOLDER=worker:bzx-grade-s9 \
    timeout 7200 "$PY" "$WT/perf/spd/bench.py" \
      --model boltz2 \
      --out "$out" \
      --chip "$CARD" \
      --arm "$spec" \
      --inputs "$IN" \
      --seed 101 \
      --warm 3 \
      --samples 5 \
      --max-parallel-samples 1 \
      --data "$DATA"
  rc=$?
  echo "$(date -u +%FT%TZ) end $MODE/$arm card=$CARD rc=$rc"
  if [ "$rc" -eq 0 ]; then
    date -u +%FT%TZ > "$out/done"
    return 0
  fi
  return "$rc"
}

run_arm n0 "$BASE_SPEC"
run_arm "$TEST_ARM" "$TEST_SPEC"

echo "$(date -u +%FT%TZ) scoring $MODE ($TEST_ARM vs n0)"
PYTHONPATH="$WT:$DOCKQ" "$PY" "$WT/perf/spd/grade.py" \
  --base n0 --test "$TEST_ARM" --mode normal --data "$DATA" "$RUN" \
  > "$GRADE_MD" 2> "$GRADE_LOG" || true
PYTHONPATH="$WT:$DOCKQ" "$PY" "$P/aa_rmsd.py" "$RUN" n0 "$TEST_ARM" \
  > "$AA_TXT" 2>&1 || true
python3 "$P/walls.py" "$RUN" "n0,$TEST_ARM" \
  > "$WALLS_TXT" 2>&1 || true

date -u +%FT%TZ > "$RUN/done.$TEST_ARM"
echo "$(date -u +%FT%TZ) ALL DONE $MODE"
