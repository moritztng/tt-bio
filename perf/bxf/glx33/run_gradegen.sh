#!/usr/bin/env bash
set -u
CHIP="$1"; ARM="$2"
BASE=/home/ttuser/bxf/bxf-rfd4
OUT="$BASE/grade33"
LOG="$OUT/logs/gen_${ARM}_c${CHIP}.log"
echo $$ > "$OUT/logs/gen_${ARM}_c${CHIP}.pid"
exec >> "$LOG" 2>&1
export PATH="/home/ttuser/bzg/env/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export TT_BIO_CACHE="/home/ttuser/bzg/cache"
export TT_METAL_CACHE_PATH="$BASE/.metal-cache-c${CHIP}"
export TMPDIR="$BASE/tmp"
export TT_VISIBLE_DEVICES="$CHIP" TT_BIO_LEASE_CARDS="$CHIP" TT_BIO_LEASE_HOLDER="worker:bxf-rfd4"
export TT_METAL_WATCHER_DISABLE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
mkdir -p "$TT_METAL_CACHE_PATH"
WEIGHTS=$(ls -d /home/ttuser/bzg/cache/hf/models--nvidia--RFD4-Proteina/snapshots/*/ | head -1)
SPEC=perf/dsfix/fixtures/rfd4_S336.yaml
COMMON_ENV=(TT_BIO_T2_SBW=4 TT_BIO_T2_LN_FUSED=3 TT_BIO_T2_ZW=1 TT_BIO_T1_LN_FUSED=3 TT_BIO_T1_LN_BATCH=0 TT_BIO_T1_GATH_WR=1)
V6_LOFI="+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi"
V6_TOK="+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_min_mm_f16,+tok_mm2d"
if [ -n "$(who)" ]; then echo "FOREIGN LOGIN ON .33, ABORTING"; exit 99; fi
case "$ARM" in
  base)  WT=wt-main;     declare -a ENVS=() ;;
  stack) WT=wt-bhsmall;  declare -a ENVS=("${COMMON_ENV[@]}" "TT_BIO_LEVERS=${V6_LOFI},${V6_TOK},+trimul_t1_fgmask,+trimul_t1_stats") ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac
cd "$BASE/$WT" || exit 1
# tt_bio must resolve from the worktree, not the shared /home/ttuser/bzg/tt-bio checkout
export PYTHONPATH="$BASE/$WT:$BASE/$WT/perf"
echo "=== $(date -u +%FT%TZ) gen $ARM chip=$CHIP pid=$$ sha=$(git rev-parse --short HEAD) seeds 0..31 ==="
timeout -s INT -k 120 14400 env "${ENVS[@]}" python3 perf/rfd4/e2e/design.py \
  --spec "$SPEC" --weights "$WEIGHTS" --rng upstream --seeds $(seq 0 31) --out "$OUT/$ARM"
RC=$?
echo "=== $(date -u +%FT%TZ) gen $ARM rc=$RC ==="
ls "$OUT/$ARM"/*_generated.cif 2>/dev/null | wc -l
