#!/usr/bin/env bash
# Mol-1 (bxf-mol1): does `ws_bh_chunks` pay only when `trimul_t1_wstream` is armed?
#
# The isolated A/B/B/A (wsbh_price.sh) prices it on top of L3_CLEAN alone, where the first legs read
# it as a small LOSS (a1 40.889 vs b1 41.264 s/fold @ 1312 MHz). Both levers widen what streams
# through L1, so the interesting case is the one the `safe` arm actually ships: with wstream armed.
# Same within-chip A/B/B/A, same width and input, so the two ABBAs are directly comparable.
#
# Usage: wsbh_interact.sh [chip] [input]   (waits for the chip to come free, then runs)
set -u
CHIP="${1:-16}"
INPUT="${2:-9TH6_512}"
LAB=/home/ttuser/bxf/bxf-mol1-v3
OUT=$LAB/artifacts/bxf-mol1/wsi_c$CHIP
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"
WS="$L3_CLEAN+trimul_t1_wstream"

mkdir -p "$OUT"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PGID=$(ps -o pgid= -p $$ | tr -d " ")
claimed() { case " $($PY "$CHIPOWN" claimed --exclude-pgid "$PGID" 2>/dev/null) " in *" $CHIP "*) return 0;; *) return 1;; esac; }

# Wait for the chip to come free (the isolated ABBA ahead of us), up to 3 h, then take it.
waited=0
while claimed; do
  [ "$waited" -ge 10800 ] && { echo "$(date -u +%FT%TZ) GIVING UP: chip $CHIP still claimed after 3 h" >> "$OUT/run.log"; exit 3; }
  sleep 120; waited=$((waited+120))
done
echo "$(date -u +%FT%TZ) chip $CHIP free after ${waited}s wait" >> "$OUT/run.log"

rate_leg() {  # <name> <levers>
  local name="$1" levers="$2"
  [ -s "$OUT/$name/res.json" ] && return 0
  if claimed; then echo "$(date -u +%FT%TZ) REFUSED $name: chip $CHIP claimed" >> "$OUT/run.log"; return 1; fi
  export PYTHONPATH="$LAB" TT_METAL_CACHE="$LAB/.metal-cache-c$CHIP"
  mkdir -p "$TT_METAL_CACHE" "$OUT/$name"; cd "$LAB" || return 2
  echo "$(date -u +%FT%TZ) START $name (rate B=4)" >> "$OUT/run.log"
  timeout 3600 "$PY" perf/bxf_mol1/rate.py --width 4 --no-overlap --warmup 1 --duration-s 1 \
    --min-folds 4 --max-folds 4 --label "$name" --levers="$levers" \
    --out "$OUT/$name/res.json" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc" >> "$OUT/run.log"
}

rate_leg wsi_a1 "$WS"
rate_leg wsi_b1 "$WS+ws_bh_chunks"
rate_leg wsi_b2 "$WS+ws_bh_chunks"
rate_leg wsi_a2 "$WS"
echo "=== wsi done $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
