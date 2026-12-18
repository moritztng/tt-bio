#!/usr/bin/env bash
# Guarded Galaxy .33 runner for bxf-mol1 (booked chips: 4, 6, 7, 10; 160 W via keep160.sh).
# Checks /home/ttuser/bzg/census/guard.sh before launch and every 5 min; kills job group on foreign use.
# Usage: glx33_run.sh <chip> <mode> [run_tag]
#   modes: hostprof | diag | rate_fast | rate_l3
set -u
CHIP="${1:?chip}"
MODE="${2:?mode}"
TAG="${3:-glx33_${MODE}_c${CHIP}}"

WT=/home/ttuser/bxf/bxf-mol1
PY=/home/ttuser/bzg/env/bin/python3
PYSPY=/home/ttuser/.local/bin/py-spy
GUARD=/home/ttuser/bzg/census/guard.sh
OUT="$WT/artifacts/bxf-mol1/$TAG"
LOG="$OUT/run.log"
STATUS="$OUT/status"
ALERT="$OUT/ALERT"
mkdir -p "$OUT"
cd "$WT" || exit 1

export TT_VISIBLE_DEVICES="$CHIP"
export TT_BIO_LEASE_CARDS="$CHIP"
export TT_BIO_LEASE_HOLDER="worker:bxf-mol1"
export TT_BIO_CACHE=/home/ttuser/bzg/cache
export BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE="$WT/.metal-cache-c${CHIP}"
export PYTHONPATH="$WT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"

if [ "${4:-}" != "--inner" ]; then
  g=$(bash "$GUARD" 2>&1) || {
    echo "$(date -u +%FT%TZ) REFUSED: $g" | tee "$ALERT" "$STATUS" >> "$LOG"
    exit 3
  }
  echo "=== $TAG START $(date -u +%FT%TZ) host=$(hostname) chip=$CHIP mode=$MODE sha=$(git rev-parse --short HEAD) guard=$g ===" >> "$LOG"
  echo "running chip=$CHIP mode=$MODE start=$(date -u +%FT%TZ)" > "$STATUS"
  setsid bash "$WT/perf/bxf_mol1/glx33_run.sh" "$CHIP" "$MODE" "$TAG" --inner >> "$LOG" 2>&1 < /dev/null &
  J=$!
  echo "$J" > "$OUT/pid"
  while kill -0 "$J" 2>/dev/null; do
    for _ in $(seq 60); do
      sleep 5
      kill -0 "$J" 2>/dev/null || break
    done
    kill -0 "$J" 2>/dev/null || break
    g=$(bash "$GUARD" 2>&1) || {
      echo "$(date -u +%FT%TZ) KILLED-FOREIGN: $g" | tee -a "$ALERT" >> "$LOG"
      kill -INT -- -"$J" 2>/dev/null || true
      sleep 15
      kill -9 -- -"$J" 2>/dev/null || true
      echo "killed-foreign $(date -u +%FT%TZ)" > "$STATUS"
      exit 4
    }
  done
  wait "$J"
  rc=$?
  echo "=== $TAG END rc=$rc $(date -u +%FT%TZ) ===" >> "$LOG"
  echo "done rc=$rc end=$(date -u +%FT%TZ)" > "$STATUS"
  exit "$rc"
fi

BHV2_FAST="+triatt_ln+triatt_ln_b8+triatt_ln_b8g+apb_ln+apb_sdpa+apb_qkvf+ws_ln+ws_lofi+ws_psilu+trimul_sig6+trimul_t1w8+trimul_bres_bh+trimul_t1_dram+trimul_t1g8+edm_device"
L3_CLEAN="+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_ln+ws_ln_resid+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g"
WAVE2="+pair_ln+pair_ln_hm+trimul_t1_fgate+trimul_t1b8"
L3_WAVE2="${L3_CLEAN}${WAVE2}"
FAST_ALL="${BHV2_FAST}+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_ln_resid+apb_qkvg+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g${WAVE2}"

run_rate() {
  local name="$1"; shift
  local j="$OUT/${name}.json"
  if [ -f "$j" ] && grep -q summary "$j" 2>/dev/null; then
    echo "=== SKIP $name ==="
    return 0
  fi
  echo "=== LEG $name START $(date -u +%FT%TZ) ==="
  timeout 1800 "$PY" "$WT/perf/bxf_mol1/rate.py" --label "$name" --out "$j" "$@" > "$OUT/${name}.log" 2>&1
  local rc=$?
  echo "=== LEG $name DONE rc=$rc $(date -u +%FT%TZ) ==="
  tail -n 3 "$OUT/${name}.log" 2>/dev/null || true
}

prof_leg() {
  local name="$1" width="$2" warm="$3" steady="$4" tmo="$5"
  echo "=== PROF $name START $(date -u +%FT%TZ) ==="
  timeout "$tmo" "$PYSPY" record --format speedscope --rate 100 --idle --threads \
      -o "$OUT/$name.speedscope.json" -- \
      "$PY" "$WT/perf/bxf_mol1/hostprof.py" --width "$width" --warmup "$warm" \
      --steady "$steady" --label "$name" --out "$OUT/$name.meta.json" > "$OUT/$name.log" 2>&1
  echo "=== PROF $name DONE rc=$? $(date -u +%FT%TZ) ==="
  grep -E "^\[(cold|warm|steady|hostprof)" "$OUT/$name.log" | tail -6
  if [ -s "$OUT/$name.speedscope.json" ] && [ -s "$OUT/$name.meta.json" ]; then
    "$PY" "$WT/perf/bxf_mol1/prof_summarize.py" "$OUT/$name.speedscope.json" \
        "$OUT/$name.meta.json" --out "$OUT/$name.summary.json" > "$OUT/$name.summary.txt" 2>&1
    cat "$OUT/$name.summary.txt"
  fi
}

case "$MODE" in
  hostprof)
    prof_leg b1 1 1 2 1500
    prof_leg b4 4 0 1 2100
    ;;
  diag)
    echo "=== CENSUS START $(date -u +%FT%TZ) ==="
    timeout 900 "$PY" "$WT/perf/bxf_mol1/census.py" --out "$OUT/census_normal.json" > "$OUT/census_normal.log" 2>&1
    echo "=== CENSUS DONE rc=$? $(date -u +%FT%TZ) ==="
    tail -n 25 "$OUT/census_normal.log" 2>/dev/null || true

    echo "=== WAVE2 START $(date -u +%FT%TZ) ==="
    timeout 1800 "$PY" "$WT/perf/bxf_mol1/bench_wave2.py" > "$OUT/bench_wave2.log" 2>&1
    echo "=== WAVE2 DONE rc=$? $(date -u +%FT%TZ) ==="
    cat "$OUT/bench_wave2.log" 2>/dev/null || true
    ;;
  rate_fast)
    run_rate main_normal_b4 --width 4 --no-overlap --warmup 0 --duration-s 190 --min-folds 8
    run_rate main_fast_b1_overlap --fast --width 1 --overlap --warmup 1 --duration-s 190 --min-folds 4
    run_rate main_fast_b4 --fast --width 4 --no-overlap --warmup 0 --duration-s 190 --min-folds 8
    run_rate fast_bhv2_b4 --fast --width 4 --no-overlap --levers "$BHV2_FAST" --warmup 0 --duration-s 190 --min-folds 8
    ;;
  rate_l3)
    run_rate cand_l3_clean_b4 --width 4 --no-overlap --levers "$L3_CLEAN" --warmup 0 --duration-s 190 --min-folds 8
    run_rate cand_l3_wave2_b4 --width 4 --no-overlap --levers "$L3_WAVE2" --warmup 0 --duration-s 190 --min-folds 8
    run_rate cand_l3_wave2_fast_b4 --fast --width 4 --no-overlap --levers "$FAST_ALL" --warmup 0 --duration-s 190 --min-folds 8
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac
