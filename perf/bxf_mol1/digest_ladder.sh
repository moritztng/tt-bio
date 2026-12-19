#!/usr/bin/env bash
# Mol-1 digest ladder (bxf-mol1): which of `trimul_t1_wstream` / `ws_bh_chunks` moves the OUTPUT?
#
# WHY: `bxf-trimul` closed wstream as BIT-IDENTICAL on Mol-1 (c_z 448, 4 seeds x 4 chips). If that
# holds inside the L3_CLEAN stack, then `L3_CLEAN + wstream` carries L3_CLEAN's own two-set PASS and
# needs no grade of its own, and only `ws_bh_chunks` (an L1 chunk-budget change, so a different
# accumulate order) owes one. Five .33 chips are currently folding 48-fold grade arms for stacks that
# may not need them; three short bench legs answer it.
#
# Each leg is one arm on one input, cold + `--warm 1`, through perf/spd/bench.py, which records the
# coords digest, pLDDT, AICLK sampled DURING the rep, and `reach.trimul_t1_ws` (the witness count the
# wstream row requires: a leg that asked for the lever and streamed zero calls is a FAILED leg).
#
# Usage: digest_ladder.sh [chip] [input]        (runs on Galaxy .33, lab tree, serial, ~30 min)
set -u
CHIP="${1:-16}"
INPUT="${2:-9TH6_512}"
TREE=${TREE:-/home/ttuser/bxf/bxf-mol1-v3}
OUT=$TREE/artifacts/bxf-mol1/digladder_c$CHIP
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"

mkdir -p "$OUT"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export TT_METAL_CACHE=$TREE/.metal-cache-c$CHIP
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export PYTHONPATH=$TREE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$TREE" || exit 2

# The ladder exports TT_VISIBLE_DEVICES itself, so chipown sees this very shell as a holder:
# exclude our own process group, the way galaxy-fill's run_chip2.sh does.
PGID=$(ps -o pgid= -p $$ | tr -d " ")
claimed() { case " $($PY "$CHIPOWN" claimed --exclude-pgid "$PGID" 2>/dev/null) " in *" $CHIP "*) return 0;; *) return 1;; esac; }

leg() {  # <name> <lever string>
  local name="$1" levers="$2"
  [ -s "$OUT/$name/bench.jsonl" ] && { echo "$(date -u +%FT%TZ) SKIP $name (already has folds)" >> "$OUT/run.log"; return 0; }
  if claimed; then echo "$(date -u +%FT%TZ) REFUSED $name: chip $CHIP is claimed" >> "$OUT/run.log"; return 3; fi
  echo "$(date -u +%FT%TZ) START $name" >> "$OUT/run.log"
  timeout 7200 "$PY" perf/spd/bench.py --model mol1 --out "$OUT/$name" --chip "$CHIP" \
    --arm "$name:L=$levers" --inputs "$INPUT" --seed 101 --warm 1 \
    --data /home/ttuser/bxf/spd-data > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc folds=$(wc -l < "$OUT/$name/bench.jsonl" 2>/dev/null || echo 0)" >> "$OUT/run.log"
  return $rc
}

leg dl3   "$L3_CLEAN"
leg dws   "$L3_CLEAN+trimul_t1_wstream"
leg dsafe "$L3_CLEAN+trimul_t1_wstream+ws_bh_chunks"
leg dl3b  "$L3_CLEAN"

echo "=== ladder done $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
