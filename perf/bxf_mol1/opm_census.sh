#!/usr/bin/env bash
# Mol-1 (bxf-mol1): OPM / depth-path REACH at served MSA depth (campaign law 1219m, answered by census).
# There is no OPM lever to arm on this model (`opm_row`, `opm_depth_join`, `opm_small_depth` are
# capacity-census counters, `opm_relayout` / `opm_small` are shape-eligibility kernels), so the
# answerable question is how often each path is taken at real depth. `TT_BIO_CAPACITY_CENSUS` dumps
# the counters per pid at exit.
#
# Usage: opm_census.sh <chip> <target, e.g. 9DBP_512>
set -u
CHIP="${1:?chip}"
TARGET="${2:?target}"
LAB=/home/ttuser/bxf/bxf-mol1-v3
PY=/home/ttuser/bzg/env/bin/python3
DATA=/home/ttuser/bxf/spd-data
OUT=$LAB/artifacts/bxf-mol1/opmcensus_${TARGET}_c$CHIP
LOG=$OUT/run.log
L3="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32+trimul_t1b8_near"
mkdir -p "$OUT"
export TT_BIO_CAPACITY_CENSUS=$OUT/counters
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$LAB" TT_METAL_CACHE="$LAB/.metal-cache-c$CHIP"
cd "$LAB" || exit 2
echo "START opmcensus $TARGET chip $CHIP $(date -u +%FT%TZ)" >> "$LOG"
timeout 5400 "$PY" "$LAB/perf/spd/bench.py" --model mol1 --out "$OUT/fold" --chip "$CHIP" \
  --arm "ncensus:L=$L3" --inputs "$TARGET" --seed 101 --warm 1 --data "$DATA" >> "$LOG" 2>&1
rc=$?
echo "END opmcensus rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
