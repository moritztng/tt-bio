#!/usr/bin/env bash
# Mol-1 (bxf-mol1): served-panel A/B for `nnear` (L3_CLEAN + trimul_t1b8_near) at the shipped sample
# count, i.e. the customer-facing number rather than the page-fixture cell. Folds the 6 served *_512
# targets in one process per leg (`multitarget_cache_ab.py`, shipped `clear` cache mode).
#
# One chip runs BOTH arms so the pair is within-chip; run it on two chips with opposite orders (ab, ba)
# so leg order and drift cancel across the pair.
#
# Usage: servedab.sh <chip> <ab|ba>
set -u
CHIP="${1:?chip}"
ORDER="${2:-ab}"
LAB=/home/ttuser/bxf/bxf-mol1-v3
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
DATA=/home/ttuser/bxf/spd-data
OUTDIR=$LAB/artifacts/bxf-mol1/servedab_c$CHIP
LOG=$OUTDIR/run.log
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"
NNEAR="$L3_CLEAN+trimul_t1b8_near"

mkdir -p "$OUTDIR"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$LAB" TT_METAL_CACHE="$LAB/.metal-cache-c$CHIP"
PGID=$(ps -o pgid= -p $$ | tr -d " ")
claimed() { case " $($PY "$CHIPOWN" claimed --exclude-pgid "$PGID" 2>/dev/null) " in *" $CHIP "*) return 0;; *) return 1;; esac; }
waited=0
while claimed; do
  [ "$waited" -ge 3600 ] && { echo "GIVING UP: chip $CHIP claimed after 1 h $(date -u +%FT%TZ)" >> "$LOG"; exit 3; }
  sleep 120; waited=$((waited+120))
done
cd "$LAB" || exit 2

leg() {  # <tag> <levers>
  local tag=$1 lev=$2 rc
  echo "START $tag $(date -u +%FT%TZ)" >> "$LOG"
  timeout 14400 "$PY" "$LAB/perf/bxf_mol1/multitarget_cache_ab.py" --tree "$LAB" --data "$DATA" \
    --chip "$CHIP" --samples 5 --passes 2 --cache-mode clear --levers "$lev" --label "$tag" \
    --out "$OUTDIR/$tag.json" >> "$LOG" 2>&1
  rc=$?
  echo "END $tag rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
}

case "$ORDER" in
  ab) leg sa1 "$L3_CLEAN"; leg sb1 "$NNEAR";;
  ba) leg sb2 "$NNEAR";   leg sa2 "$L3_CLEAN";;
  *) echo "bad order"; exit 2;;
esac
echo "=== servedab $ORDER done $(date -u +%FT%TZ) ===" >> "$LOG"
