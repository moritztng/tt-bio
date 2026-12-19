#!/usr/bin/env bash
# Mol-1: fresh per-stage device attribution on the LANDED + nnear stack, to aim the next kernel line.
set -u
CHIP="${1:?chip}"
LAB=/home/ttuser/bxf/bxf-mol1-v3
PY=/home/ttuser/bzg/env/bin/python3
OUT=$LAB/artifacts/bxf-mol1/subprof_nnear_c$CHIP
LOG=$OUT/run.log
L3="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32+trimul_t1b8_near"
mkdir -p "$OUT"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$LAB" TT_METAL_CACHE="$LAB/.metal-cache-c$CHIP"
cd "$LAB" || exit 2
echo "START subprof_nnear chip $CHIP $(date -u +%FT%TZ)" >> "$LOG"
timeout 7200 "$PY" "$LAB/perf/bxf_mol1/subprof.py" --out "$OUT/res.json" --levers "$L3" >> "$LOG" 2>&1
rc=$?
echo "END subprof_nnear rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
