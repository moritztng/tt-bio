#!/usr/bin/env bash
set -u
CHIP="$1"; REPS="${2:-2}"
BASE=/home/ttuser/bxf/bxf-rfd4
OUT="$BASE/confirm33"
LOG="$OUT/confirm_c${CHIP}.log"
echo $$ > "$OUT/confirm_c${CHIP}.pid"
exec >> "$LOG" 2>&1
export PATH="/home/ttuser/bzg/env/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export TT_BIO_CACHE="/home/ttuser/bzg/cache"
export TT_METAL_CACHE_PATH="$BASE/.metal-cache-c${CHIP}"
export TMPDIR="$BASE/tmp"
export TT_VISIBLE_DEVICES="$CHIP" TT_BIO_LEASE_CARDS="$CHIP" TT_BIO_LEASE_HOLDER="worker:bxf-rfd4"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p "$TT_METAL_CACHE_PATH"
COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1)
V6_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi"
V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
run_arm() {
  local label="$1" wt="$2" width="$3" levers="$4" common="$5"
  if [ -n "$(who)" ]; then echo "=== $(date -u +%FT%TZ) FOREIGN LOGIN, STOP ==="; exit 99; fi
  local dir="$OUT/$label"
  [ -f "$dir/done" ] && { echo "=== skip $label ==="; return 0; }
  rm -rf "$dir"; mkdir -p "$dir"
  echo "=== $(date -u +%FT%TZ) START $label chip=$CHIP load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
  cd "$BASE/$wt" || return 1
  local -a envs=()
  [ "$common" = yes ] && envs=("${COMMON_ENV[@]}")
  [ -n "$levers" ] && envs+=("TT_BIO_LEVERS=$levers")
  timeout -s INT -k 60 1800 env "${envs[@]}" python3 perf/bxf/rfd4_pack.py \
      --out "$dir/result.json" --legs b16 --width "$width" --designs 16 --reps 1
  local rc=$?
  echo "=== $(date -u +%FT%TZ) END $label rc=$rc ==="
  [ $rc -eq 0 ] && touch "$dir/done"
  return 0
}
for r in $(seq 0 $((REPS-1))); do
  # forward on even reps, reverse on odd: clock or host drift lands on both arms
  if [ $((r % 2)) -eq 0 ]; then ORDER="mw4 mw8 vfg v6"; else ORDER="v6 vfg mw8 mw4"; fi
  for a in $ORDER; do
    case $a in
      mw4) run_arm "c${CHIP}_r${r}_main_w4" wt-main 4 "" no ;;
      mw8) run_arm "c${CHIP}_r${r}_main_w8" wt-main 8 "" no ;;
      vfg) run_arm "c${CHIP}_r${r}_v6fg_w8" wt-bhsmall 8 "${V6_LOFI},${V6_TOK},+trimul_t1_fgmask,+trimul_t1_stats" yes ;;
      v6)  run_arm "c${CHIP}_r${r}_v6_w8"   wt-bhsmall 8 "${V6_LOFI},${V6_TOK}" yes ;;
    esac
  done
done
echo "=== $(date -u +%FT%TZ) confirm chain chip $CHIP finished ==="
