#!/usr/bin/env bash
# Mol-1 rate-cell WIDTH sweep: the SAME command on both arms, the lever string the only difference.
# The 1.5x bar is read on the `rate` cell "at best width", so a width that helps must be priced on
# the unarmed base too (fair-comparison rule: one protocol both sides).
#   usage: width_sweep.sh <chip> <width> <base|nnear> [tree]
set -u
CHIP="${1:?chip}"; W="${2:?width}"; ARM="${3:?base|nnear}"; LAB="${4:-$(cd "$(dirname "$0")/../.." && pwd)}"
PY=${PY:-/home/ttuser/bzg/env/bin/python3}
L3="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"
case "$ARM" in
  base)  LEV="" ;;
  nnear) LEV="$L3+trimul_t1b8_near" ;;
  *) echo "arm must be base or nnear" >&2; exit 2 ;;
esac
OUT=$LAB/artifacts/bxf-mol1/width_${ARM}_w${W}_c$CHIP
LOG=$OUT/run.log
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$LAB" TT_METAL_CACHE="$LAB/.metal-cache-c$CHIP"
cd "$LAB" || exit 2
echo "START width arm=$ARM w=$W chip=$CHIP $(date -u +%FT%TZ)" >> "$LOG"
if [ -n "$LEV" ]; then
  timeout 3600 "$PY" "$LAB/perf/bxf_mol1/rate.py" --fast --width "$W" --label "w${W}_${ARM}" \
      --levers "$LEV" --out "$OUT/res.json" >> "$LOG" 2>&1
  rc=$?
else
  timeout 3600 "$PY" "$LAB/perf/bxf_mol1/rate.py" --fast --width "$W" --label "w${W}_${ARM}" \
      --out "$OUT/res.json" >> "$LOG" 2>&1
  rc=$?
fi
echo "END width arm=$ARM w=$W rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
