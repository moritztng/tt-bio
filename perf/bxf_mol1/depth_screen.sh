#!/usr/bin/env bash
# Mol-1 (bxf-mol1): screen the OPM / MSA-depth lever class at SERVED depth (campaign law 1219m).
#
# The rate cell's `cdk2x2_512` page fixture carries 35 MSA rows, so every depth-path lever reads NULL
# on it by construction. The served panel does not: 9DBP_512 has 12160 MSA rows, 28VJ_512 has 3358
# (`artifacts/bxf-mol1/cache_sig_census_512panel.json`). This runs a within-chip A/B/B/A on ONE served
# target with the landed stack as A and the landed stack + an OPM lever set as B.
#
# Untimed cell rules still apply: same chip, same tree, AICLK recorded per fold by bench.py, and the
# ratio is only quoted with the clock beside it.
#
# Usage: depth_screen.sh <chip> <target, e.g. 9DBP_512> <lever-set, e.g. +opm_row+opm_depth_join>
set -u
CHIP="${1:?chip}"
TARGET="${2:?target}"
ADD="${3:?lever set to add, e.g. +opm_row+opm_depth_join+opm_small_depth}"
LAB=/home/ttuser/bxf/bxf-mol1-v3
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
DATA=/home/ttuser/bxf/spd-data
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"
PAIR="${L3_CLEAN/+ws_hsplit/-ws_hsplit}+trimul_t1b8_near"

OUTDIR=$LAB/artifacts/bxf-mol1/depth_${TARGET}_c$CHIP
LOG=$OUTDIR/run.log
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
  timeout 5400 "$PY" "$LAB/perf/spd/bench.py" --model mol1 --out "$OUTDIR/$tag" --chip "$CHIP" \
    --arm "$tag:L=$lev" --inputs "$TARGET" --seed 101 --warm 2 --data "$DATA" >> "$LOG" 2>&1
  rc=$?
  echo "END $tag rc=$rc $(date -u +%FT%TZ)" >> "$LOG"
}

leg da1 "$PAIR"
leg db1 "$PAIR$ADD"
leg db2 "$PAIR$ADD"
leg da2 "$PAIR"
echo "=== depth screen done $(date -u +%FT%TZ) ===" >> "$LOG"
