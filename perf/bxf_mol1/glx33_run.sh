#!/usr/bin/env bash
# Guarded Galaxy .33 runner for bxf-mol1 (booked chips: 4, 6, 7, 10; 160 W via keep160.sh).
# Runs /home/ttuser/bzg/census/guard.sh before launch and every 5 min; treats ttuser processes under
# /home/ttuser/bxf/ as ours (matching Moritz's 2026-12-18T11:06:30Z .33 claim) while stopping
# immediately on any non-ttuser process, interactive login, foreign claim, or process outside bzg/bxf.
# Usage: glx33_run.sh <chip> <mode> [run_tag]
#   modes: hostprof | diag | diag_stack | rate_fast | rate_l3 | rate_sweep | grade_fast_s11 | grade_fast_s512
set -u
CHIP="${1:?chip}"
MODE="${2:?mode}"
TAG="${3:-glx33_${MODE}_c${CHIP}}"

WT=/home/ttuser/bxf/bxf-mol1
PY=/home/ttuser/bzg/env/bin/python3
PYSPY=/home/ttuser/.local/bin/py-spy
GUARD=/home/ttuser/bzg/census/guard.sh
SPD_DATA=/home/ttuser/bxf/spd-data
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

check_guard() {
  local raw foreign
  raw=$(bash "$GUARD" 2>&1)
  if [ $? -eq 0 ]; then
    echo "CLEAN"
    return 0
  fi
  foreign=$(printf '%s\n' "$raw" | grep '^FOREIGN:' | grep -v -E '^FOREIGN:chip pid [0-9]+ user=ttuser (cwd=/home/ttuser/bxf(/| )|.*cmd=[^ ]*/home/ttuser/bxf/)')
  if [ -z "$foreign" ]; then
    echo "CLEAN(bxf-allowed)"
    return 0
  fi
  printf '%s\n' "$foreign"
  return 1
}

if [ "${4:-}" != "--inner" ]; then
  g=$(check_guard) || {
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
    g=$(check_guard) || {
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

BHV2_FAST="+apb_ln+apb_qkvf+apb_sdpa+edm_device+triatt_ln+triatt_ln_b8+triatt_ln_b8g+trimul_bres_bh+trimul_sig6+trimul_t1_dram+trimul_t1g8+trimul_t1w8+ws_ln+ws_lofi+ws_psilu"
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"
L3_AGG_NORMAL="${L3_CLEAN}+trimul_t1b8_near+trimul_t1_fgmask+trimul_bres_hifi2+trimul_bres_b8+trimul_gin_hifi2+trimul_sig6+ws_lofi+triatt_lofi_sn"
L3_AGG_FAST="${L3_AGG_NORMAL}+triatt_lofi+triatt_hifi2+dit_mod16"
# Wave-3: drop ws_hsplit (regressed pairformer_320.trans_z +0.36s in census_l3_clean), add Wave-3 T2 HiFi2/WMC + T1 stats + triatt_hifi2/lofi + ws_lofi
W3_TRUNK="${L3_AGG_NORMAL}-ws_hsplit+trimul_tail_hifi2+trimul_t2_wmc+trimul_t1_stats+trimul_t1_stats2+triatt_lofi+triatt_hifi2+pair_bias_fuse+dit_act_l1+dit_cond_grid+dit_cond_steps+dit_tl1+dit_s16+dit_rec_at+dit_rec_g+dit_qkvf_h4+adaln_at+atomp_dev+ie_dev+mask_at_mix+mask_at_mix_z8"
W3_TRUNK_TAB8="${W3_TRUNK}+triatt_ln_b8+triatt_ln_b8g"
W3_FAST="${W3_TRUNK}+${BHV2_FAST}+dit_mod16+dit_mask8+dit_w8"
W3_HSPLIT_TUNE="${W3_TRUNK}+ws_hsplit+ws_hsplit_wmc+ws_hsplit_seed+ws_hsplit_mmred"

S11="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ"
S512="9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,9LLG_512,28VJ_512,9HL2_512,9DBP_512,9PCQ_512"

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

run_census() {
  local name="$1" lev="$2"; shift 2
  local j="$OUT/${name}.json"
  if [ -f "$j" ] && grep -q fine_rows "$j" 2>/dev/null; then
    echo "=== SKIP $name ==="
    return 0
  fi
  echo "=== CENSUS $name START $(date -u +%FT%TZ) ==="
  TT_BIO_LEVERS="$lev" timeout 1200 "$PY" "$WT/perf/bxf_mol1/census.py" --out "$j" "$@" > "$OUT/${name}.log" 2>&1
  local rc=$?
  echo "=== CENSUS $name DONE rc=$rc $(date -u +%FT%TZ) ==="
  tail -n 35 "$OUT/${name}.log" 2>/dev/null || true
}

run_grade_arm() {
  local arm_dir="$1" arm_spec="$2" inputs="$3"
  local jl="$OUT/$arm_dir/bench.jsonl"
  if [ -f "$jl" ] && [ "$(wc -l < "$jl")" -ge 44 ]; then
    echo "=== SKIP GRADE $arm_dir (44 lines present) ==="
    return 0
  fi
  echo "=== GRADE $arm_dir START $(date -u +%FT%TZ) arm=$arm_spec ==="
  timeout 14400 "$PY" "$WT/perf/spd/bench.py" --model mol1 --out "$OUT/$arm_dir" \
      --chip "$CHIP" --arm "$arm_spec" --inputs "$inputs" --seed 101 --warm 3 \
      --data "$SPD_DATA" > "$OUT/${arm_dir}.log" 2>&1
  local rc=$?
  echo "=== GRADE $arm_dir DONE rc=$rc lines=$(wc -l < "$jl" 2>/dev/null || echo 0) $(date -u +%FT%TZ) ==="
  tail -n 5 "$OUT/${arm_dir}.log" 2>/dev/null || true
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
  diag_stack)
    echo "=== WAVE2 START $(date -u +%FT%TZ) ==="
    timeout 1800 "$PY" "$WT/perf/bxf_mol1/bench_wave2.py" > "$OUT/bench_wave2.log" 2>&1
    echo "=== WAVE2 DONE rc=$? $(date -u +%FT%TZ) ==="
    cat "$OUT/bench_wave2.log" 2>/dev/null || true

    run_census census_l3_clean "$L3_CLEAN"
    run_census census_l3_agg_normal "$L3_AGG_NORMAL"
    run_census census_l3_agg_fast "$L3_AGG_FAST" --fast
    ;;
  rate_sweep)
    run_rate main_normal_b4 --width 4 --no-overlap --warmup 0 --duration-s 190 --min-folds 8
    run_rate fast_bhv2_b4 --fast --width 4 --no-overlap --levers "$BHV2_FAST" --warmup 0 --duration-s 190 --min-folds 8
    run_rate cand_l3_clean_b4 --width 4 --no-overlap --levers "$L3_CLEAN" --warmup 0 --duration-s 190 --min-folds 8
    run_rate cand_l3_agg_normal_b4 --width 4 --no-overlap --levers "$L3_AGG_NORMAL" --warmup 0 --duration-s 190 --min-folds 8
    run_rate cand_l3_agg_fast_b4 --fast --width 4 --no-overlap --levers "$L3_AGG_FAST" --warmup 0 --duration-s 190 --min-folds 8
    ;;
  grade_fast_s11)
    run_grade_arm fbase "fbase:fast" "$S11"
    run_grade_arm ftest "ftest:fast:L=$BHV2_FAST" "$S11"
    ;;
  grade_fast_s512)
    run_grade_arm fbase "fbase:fast" "$S512"
    run_grade_arm ftest "ftest:fast:L=$BHV2_FAST" "$S512"
    ;;
  diag_wave3)
    echo "=== WAVE2 PARITY START $(date -u +%FT%TZ) ==="
    timeout 600 "$PY" "$WT/perf/bxf_mol1/bench_wave2.py" > "$OUT/bench_wave2.log" 2>&1
    echo "=== WAVE2 PARITY DONE rc=$? $(date -u +%FT%TZ) ==="
    cat "$OUT/bench_wave2.log" 2>/dev/null || true
    run_census census_w3_trunk "$W3_TRUNK"
    run_census census_w3_hsplit_tune "$W3_HSPLIT_TUNE"
    run_census census_w3_trunk_tab8 "$W3_TRUNK_TAB8"
    run_census census_w3_fast "$W3_FAST" --fast
    ;;
  rate_wave3)
    run_rate w3_trunk_b4 --width 4 --no-overlap --warmup 0 --duration-s 190 --min-folds 8 --levers "$W3_TRUNK"
    run_rate w3_trunk_tab8_b4 --width 4 --no-overlap --warmup 0 --duration-s 190 --min-folds 8 --levers "$W3_TRUNK_TAB8"
    run_rate w3_fast_b4 --fast --width 4 --no-overlap --warmup 0 --duration-s 190 --min-folds 8 --levers "$W3_FAST"
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac
