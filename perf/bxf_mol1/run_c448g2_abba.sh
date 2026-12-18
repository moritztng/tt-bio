#!/bin/bash
# ABBA rate pair on qb1 card 2: main-equivalent normal mode (lever off) vs the shipped branch default
# (trimul_t1_c448g2 in MOL1_BH_512). B=4, 512-aa cdk2x2, AICLK sampled during every fold.
# A = base (lever off), B = ship (branch default). Order A B B A so any drift cancels.
set -u
WT=/home/ttuser/.coworker/wt/bxf-mol1
OUT=$WT/artifacts/bxf-mol1/abba_c448g2_qb1c2
PY=/home/ttuser/tt-bio-dev/env/bin/python3
mkdir -p "$OUT"
cd "$WT" || exit 1
export PYTHONPATH=$WT
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-mol1
run_leg() {
  local label=$1; shift
  echo "=== LEG $label START $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
  timeout 2400 "$PY" perf/bxf_mol1/rate.py --width 4 --no-overlap --size 512 --target cdk2x2 \
      --min-folds 8 --warmup 0 --label "$label" --out "$OUT/$label.json" "$@" > "$OUT/$label.log" 2>&1
  local rc=$?
  echo "=== LEG $label DONE rc=$rc $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
  grep -h "^\[rate\]" "$OUT/$label.log" >> "$OUT/run.log" 2>/dev/null
}
run_leg base_a --levers=-trimul_t1_c448g2
run_leg ship_b
run_leg ship_b2
run_leg base_a2 --levers=-trimul_t1_c448g2
echo "=== ABBA COMPLETE $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
