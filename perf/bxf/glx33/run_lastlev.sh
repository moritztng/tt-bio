#!/usr/bin/env bash
# Close the RFD4 Blackhole ledger on the measured path: chip 0 prices sample width above 8 on the V6
# stack (the T1 budget moved under trimul_t1_lofi, so auto_width's pick may have moved too), chip 1
# screens the three levers the code reading says are inert or a regression. Both in ONE process a chip,
# interleaved reps, so every arm sees the same clock and the same box.
#
# Fixed 2026-12-18T13:2xZ: the first version ran `python3 $BASE/wt-bxf/perf/bxf/rfd4_pack.py` after
# cd-ing into wt-bhsmall. The harness puts its OWN tree on sys.path (`parents[2]`), so cwd loses: both
# legs imported main's tt_bio and died at once on `unknown precision lever 'pair_block_lofi'`. The
# engine a harness runs is the tree the HARNESS file lives in, never the cwd. Call the copy inside
# wt-bhsmall, which is what run_stack32.sh already does.
set -u
CHIP="$1"; KIND="$2"
BASE=/home/ttuser/bxf/bxf-rfd4
OUT="$BASE/lastlev"
LOG="$OUT/logs/${KIND}_c${CHIP}.log"
mkdir -p "$OUT/logs" "$OUT/width" "$OUT/levers"
echo $$ > "$OUT/logs/${KIND}_c${CHIP}.pid"
exec >> "$LOG" 2>&1
export PATH="/home/ttuser/bzg/env/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export TT_BIO_CACHE="/home/ttuser/bzg/cache"
export TT_METAL_CACHE_PATH="$BASE/.metal-cache-c${CHIP}"
export TMPDIR="$BASE/tmp"
export TT_VISIBLE_DEVICES="$CHIP" TT_BIO_LEASE_CARDS="$CHIP" TT_BIO_LEASE_HOLDER="worker:bxf-rfd4"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p "$TT_METAL_CACHE_PATH"
export TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1
V6_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi"
V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
export TT_BIO_LEVERS="${V6_LOFI},${V6_TOK},+trimul_t1_fgmask,+trimul_t1_stats"
if [ -n "$(who)" ]; then echo "=== $(date -u +%FT%TZ) FOREIGN LOGIN, STOP ==="; exit 99; fi
cd "$BASE/wt-bhsmall" || exit 1
echo "=== $(date -u +%FT%TZ) $KIND chip=$CHIP pid=$$ sha=$(git rev-parse --short HEAD) tree=$PWD ==="
case "$KIND" in
  width)
    timeout -s INT -k 120 5400 python3 perf/bxf/rfd4_pack.py \
        --out "$OUT/width/result.json" --width-legs 8,16,auto --pack b16 --designs 16 --reps 3 ;;
  levers)
    timeout -s INT -k 120 5400 python3 perf/bxf/rfd4_pack.py \
        --out "$OUT/levers/result.json" --pack b16 --width 8 --designs 16 --reps 3 \
        --lever-legs "trimul_t1_stats2;trimul_t2,pair_block_fast" ;;
  *) echo "unknown kind $KIND"; exit 2 ;;
esac
RC=$?
echo "=== $(date -u +%FT%TZ) $KIND rc=$RC ==="
exit 0
