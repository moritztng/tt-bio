#!/bin/bash
# bxf-mol1: s512 accuracy screen of L3_CLEAN against the EXISTING main-normal pool
# (artifacts/bxf-mol1/grade_norm_s512_c10/nbase, 44 paired folds, same chip, same sha).
# L3_AGG_NORMAL FAILED that panel (tm -0.0105 CI excludes 0, iptm -0.0227), so the milder
# L3_CLEAN stack is screened before any normal-mode stack is called landable.
set -u
WT=/home/ttuser/bxf/bxf-mol1
PY=/home/ttuser/bzg/env/bin/python3
CHIP=10
OUT=$WT/artifacts/bxf-mol1/grade_clean_s512_c10
mkdir -p "$OUT"
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE="$WT/.metal-cache-c${CHIP}"
export PYTHONPATH="$WT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"
S512="9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,9LLG_512,28VJ_512,9HL2_512,9DBP_512,9PCQ_512"
echo "=== CTEST START $(date -u +%FT%TZ) sha=$(git rev-parse --short HEAD) chip=$CHIP ===" >> "$OUT/run.log"
timeout 14400 "$PY" "$WT/perf/spd/bench.py" --model mol1 --out "$OUT/ctest" --chip "$CHIP" \
    --arm "ctest:L=$L3_CLEAN" --inputs "$S512" --seed 101 --warm 3 \
    --data /home/ttuser/bxf/spd-data > "$OUT/ctest.log" 2>&1
rc=$?
echo "=== CTEST DONE rc=$rc lines=$(wc -l < "$OUT/ctest/bench.jsonl" 2>/dev/null || echo 0) $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
