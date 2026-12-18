#!/usr/bin/env bash
set -u
CHIP="$1"; CHAIN="$2"; shift 2
BASE=/home/ttuser/bxf/bxf-rfd4
OUT="$BASE/screen33_v2"
LOG="$OUT/${CHAIN}_c${CHIP}.log"
echo $$ > "$OUT/${CHAIN}_c${CHIP}.pid"
exec >> "$LOG" 2>&1

export PATH="/home/ttuser/bzg/env/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export TT_BIO_CACHE="/home/ttuser/bzg/cache"
export TT_METAL_CACHE_PATH="$BASE/.metal-cache-c${CHIP}"
export TMPDIR="$BASE/tmp"
export TT_VISIBLE_DEVICES="$CHIP"
export TT_BIO_LEASE_CARDS="$CHIP"
export TT_BIO_LEASE_HOLDER="worker:bxf-rfd4"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p "$TT_METAL_CACHE_PATH"

COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1)
V6_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi"
V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
FOUR_LEV="+trimul_t1_fgmask,+trimul_t1_stats,+trimul_t2_psig,+trimul_t1b8_near"

run_arm() {
  local label="$1" wt="$2"; shift 2
  local -a envs=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
  [ "$#" -gt 0 ] && shift
  if [ -n "$(who)" ]; then echo "=== $(date -u +%FT%TZ) FOREIGN LOGIN, STOP ==="; exit 99; fi
  local dir="$OUT/$label"
  if [ -f "$dir/done" ]; then echo "=== skip $label ==="; return 0; fi
  rm -rf "$dir" && mkdir -p "$dir"
  echo "=== $(date -u +%FT%TZ) START $label wt=$wt chip=$CHIP load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
  cd "$BASE/$wt" || return 1
  timeout -s INT -k 60 1800 env "${envs[@]}" python3 perf/bxf/rfd4_pack.py --out "$dir/result.json" "$@"
  local rc=$?
  echo "=== $(date -u +%FT%TZ) END $label rc=$rc ==="
  [ $rc -eq 0 ] && touch "$dir/done"
  return 0
}

case "$CHAIN" in
  abba)
    run_arm main_b16_w4_a   wt-main    -- --legs b16 --width 4 --designs 16 --reps 1
    run_arm bhsmall_v6_w8_a wt-bhsmall "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" -- --legs b16 --width 8 --designs 16 --reps 1
    run_arm bhsmall_v6_w8_b wt-bhsmall "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" -- --legs b16 --width 8 --designs 16 --reps 1
    run_arm main_b16_w4_b   wt-main    -- --legs b16 --width 4 --designs 16 --reps 1
    ;;
  ablate)
    run_arm bhsmall_v6_w4   wt-bhsmall "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK}" -- --legs b16 --width 4 --designs 16 --reps 1
    run_arm bhsmall_lofi_w8 wt-bhsmall "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI}" -- --legs b16 --width 8 --designs 16 --reps 1
    run_arm bhsmall_v6fg_w8 wt-bhsmall "${COMMON_ENV[@]}" TT_BIO_LEVERS="${V6_LOFI},${V6_TOK},+trimul_t1_fgmask,+trimul_t1_stats" -- --legs b16 --width 8 --designs 16 --reps 1
    run_arm bhsmall_pbl_w8  wt-bhsmall TT_BIO_LEVERS="+pair_block_lofi" -- --legs b16 --width 8 --designs 16 --reps 1
    ;;
  mainstack)
    run_arm main_b16_w8     wt-main    -- --legs b16 --width 8 --designs 16 --reps 1
    run_arm main_4lev_w8    wt-main    TT_BIO_LEVERS="${FOUR_LEV}" -- --legs b16 --width 8 --designs 16 --reps 1
    run_arm main_4lev_w4    wt-main    TT_BIO_LEVERS="${FOUR_LEV}" -- --legs b16 --width 4 --designs 16 --reps 1
    ;;
esac
echo "=== $(date -u +%FT%TZ) chain $CHAIN finished ==="
