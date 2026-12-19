#!/usr/bin/env bash
# Mol-1 (bxf-mol1): grade TEST arm for the pair that rode inside `safe` (section 4g of state/bxf/MOL1.md).
# `npair` = L3_CLEAN - ws_hsplit + trimul_t1b8_near. Its base is the finished, digest-identical
# `nbase` run (s512: out/c6 or out/c10, 44/44 equal; s11: out/c13/mol1_ws_s11_base), so only the test
# arm is owed. Same bench.py invocation the galaxy-fill queue uses for every other Mol-1 grade leg.
#
# Usage: pairgrade.sh <chip> <s512|s11>
set -u
CHIP="${1:-6}"
SET="${2:-s512}"
LAB=/home/ttuser/bxf/bxf-mol1-v3
OUT=/home/ttuser/bxf/galaxy-fill/out/c$CHIP/mol1_pair_${SET}_test
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
DATA=/home/ttuser/bxf/spd-data
S11="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ"
S512="9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,9LLG_512,28VJ_512,9HL2_512,9DBP_512,9PCQ_512"
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"
PAIR="${L3_CLEAN/+ws_hsplit/-ws_hsplit}+trimul_t1b8_near"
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
  [ "$waited" -ge 7200 ] && { echo "$(date -u +%FT%TZ) GIVING UP: chip $CHIP claimed after 2 h" >> "$LOG"; exit 3; }
  sleep 120; waited=$((waited+120))
done
cd "$LAB" || exit 2
echo "$(date -u +%FT%TZ) START mol1_pair_${SET}_test on chip $CHIP (waited ${waited}s)" >> "$LOG"
timeout 14400 "$PY" "$LAB/perf/spd/bench.py" --model mol1 --out "$OUT" --chip "$CHIP" \
  --arm "npair:L=$PAIR" --inputs "$INPUTS" --seed 101 --warm 3 --data "$DATA" >> "$LOG" 2>&1
echo "$(date -u +%FT%TZ) END mol1_pair_${SET}_test rc=$?" >> "$LOG"
