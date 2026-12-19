#!/usr/bin/env bash
# Mol-1 (bxf-mol1): grade TEST arm for an arbitrary add on top of L3_CLEAN, on the lab tree.
# Its base is the finished, digest-identical `nbase` run (s512: out/c6 or out/c10; s11: out/c13), so
# only the test arm is owed. Same bench.py invocation the galaxy-fill queue uses for every Mol-1 grade.
#
# Usage: armgrade.sh <chip> <s512|s11> <arm-name> <add-string, e.g. +trimul_t1b8_near>
set -u
CHIP="${1:?chip}"
SET="${2:?s512|s11}"
ARM="${3:?arm name}"
ADD="${4:?lever add string}"
LAB=/home/ttuser/bxf/bxf-mol1-v3
OUT=/home/ttuser/bxf/galaxy-fill/out/c$CHIP/mol1_${ARM}_${SET}_test
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
DATA=/home/ttuser/bxf/spd-data
S11="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ"
S512="9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,9LLG_512,28VJ_512,9HL2_512,9DBP_512,9PCQ_512"
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"
case "$SET" in s512) INPUTS="$S512";; s11) INPUTS="$S11";; *) echo "bad set"; exit 2;; esac

mkdir -p "$OUT"
LOG=$OUT.log
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$LAB" TT_METAL_CACHE="$LAB/.metal-cache-c$CHIP"
PGID=$(ps -o pgid= -p $$ | tr -d " ")
claimed() { case " $($PY "$CHIPOWN" claimed --exclude-pgid "$PGID" 2>/dev/null) " in *" $CHIP "*) return 0;; *) return 1;; esac; }
waited=0
while claimed; do
  [ "$waited" -ge 7200 ] && { echo "GIVING UP: chip $CHIP claimed after 2 h $(date -u +%FT%TZ)" >> "$LOG"; exit 3; }
  sleep 120; waited=$((waited+120))
done
cd "$LAB" || exit 2
echo "START mol1_${ARM}_${SET}_test chip $CHIP waited ${waited}s $(date -u +%FT%TZ)" >> "$LOG"
timeout 14400 "$PY" "$LAB/perf/spd/bench.py" --model mol1 --out "$OUT" --chip "$CHIP" \
  --arm "$ARM:L=$L3_CLEAN$ADD" --inputs "$INPUTS" --seed 101 --warm 3 --data "$DATA" >> "$LOG" 2>&1
rc=$?
echo "END mol1_${ARM}_${SET}_test rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
