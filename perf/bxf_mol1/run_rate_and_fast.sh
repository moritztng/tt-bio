#!/usr/bin/env bash
# bxf-mol1: ONE batched benchlock.sh window on qb2 card 1:
#   1) origin/main normal rate baseline (B=1 overlap + B=4 predict_many)
#   2) origin/main --fast rate baseline (B=1 overlap)
#   3) --fast + (BH_V2_FAST | APB_BH_FAST) as ONE set (rate cell)
#   4) clean L3 trunk stack on normal (rate cell, w1c DiT regressions pruned)
# Then (outside benchlock, still holding chip-1 flock) synced census_normal.json.
set -u
WT=/home/ttuser/.coworker/wt/bxf-mol1
PY=/home/ttuser/tt-bio-dev/env/bin/python3
RUN="${RUN:-rate2}"; export RUN
OUT="$WT/artifacts/bxf-mol1/$RUN"
LOG="$OUT/run.log"
CHIPLOCK=/home/ttuser/spd_qb2_chip1.lock
BL=/home/ttuser/.coworker/scripts/benchlock.sh
cd "$WT" || exit 1
mkdir -p "$OUT"

export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

if [ "${1:-}" != "--inner" ]; then
  echo "=== $RUN START $(date -u +%FT%TZ) pid=$$ sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
  BENCHLOCK_WAIT_S=10800 "$BL" worker:bxf-mol1 -- \
    flock "$CHIPLOCK" bash "$WT/perf/bxf_mol1/run_rate_and_fast.sh" --inner >> "$LOG" 2>&1
  BL_RC=$?
  echo "=== $RUN BENCHLOCK_DONE rc=$BL_RC $(date -u +%FT%TZ) ===" >> "$LOG"
  # Non-timed synced census after benchlock is released (still respects chip-1 flock)
  if [ ! -s "$OUT/census_normal.json" ]; then
    echo "=== CENSUS START $(date -u +%FT%TZ) ===" >> "$LOG"
    flock "$CHIPLOCK" timeout 600 "$PY" "$WT/perf/bxf_mol1/census.py" \
      --out "$OUT/census_normal.json" >> "$OUT/census_normal.log" 2>&1
    echo "=== CENSUS DONE rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
  fi
  echo "=== $RUN ALL_DONE $(date -u +%FT%TZ) ===" >> "$LOG"
  exit $BL_RC
fi

run_leg() {
  local name="$1"; shift
  local j="$OUT/${name}.json"
  if [ -f "$j" ] && grep -q summary "$j" 2>/dev/null; then
    echo "=== SKIP existing $name ==="
    return 0
  fi
  echo "=== LEG $name START $(date -u +%FT%TZ) ==="
  timeout 1800 "$PY" "$WT/perf/bxf_mol1/rate.py" --label "$name" --out "$j" "$@" > "$OUT/${name}.log" 2>&1
  local rc=$?
  echo "=== LEG $name DONE rc=$rc $(date -u +%FT%TZ) ==="
  tail -n 3 "$OUT/${name}.log" 2>/dev/null || true
  return 0
}

# 1. origin/main normal rate baseline: B=1 overlap (worker.py path)
run_leg main_normal_b1_overlap --width 1 --overlap --warmup 1 --duration-s 190 --min-folds 4

# 2. origin/main normal rate baseline: B=4 (predict_many / fold_many path)
run_leg main_normal_b4 --width 4 --no-overlap --warmup 0 --duration-s 190 --min-folds 8

# 2b. origin/main normal rate at B=8 (widest batch; DRAM bounds B)
run_leg main_normal_b8 --width 8 --no-overlap --warmup 0 --duration-s 190 --min-folds 16

# 3. origin/main --fast rate baseline: B=1 overlap
run_leg main_fast_b1_overlap --fast --width 1 --overlap --warmup 1 --duration-s 190 --min-folds 4

# 4. --fast + (BH_V2_FAST | APB_BH_FAST) as ONE set (sub-additive, orchestrator ask)
BHV2_FAST="+triatt_ln+triatt_ln_b8+triatt_ln_b8g+apb_ln+apb_sdpa+apb_qkvf+ws_ln+ws_lofi+ws_psilu+trimul_sig6+trimul_t1w8+trimul_bres_bh+trimul_t1_dram+trimul_t1g8+edm_device"
run_leg fast_bhv2_b1_overlap --fast --width 1 --overlap --levers "$BHV2_FAST" --warmup 1 --duration-s 160 --min-folds 4

# 5. clean L3 trunk stack on normal (triatt_sdpa_tail H=10/14 + dead-lever fix + clean pair/apb/t1)
L3_CLEAN="+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_ln+ws_ln_resid+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g"
run_leg cand_l3_clean_b1_overlap --width 1 --overlap --levers "$L3_CLEAN" --warmup 1 --duration-s 160 --min-folds 4

# 6. clean L3 trunk stack at B=4 (the bar reads on the best-width rate cell)
run_leg cand_l3_clean_b4 --width 4 --no-overlap --levers "$L3_CLEAN" --warmup 0 --duration-s 190 --min-folds 8
