#!/usr/bin/env bash
# bxf-ddev2 on BH Galaxy .33: stage + sub-op host-enqueue vs device-drain profile of the fastnk_b8_ws
# candidate, at width 1 and width 8. Separate from fast_pass2_33.sh so it can be fixed while that runs.
# `--levers=<value>` (not `--levers <value>`): the set starts with `-ws_chain`, which argparse reads as a flag.
set -u
CHIP=$1
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/pass2
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$WT" || exit 1
WS="-ws_chain-ws_ln+triatt_sdpa_tail+triatt_tail_wmc+triatt_tail_t_pipe+triatt_tail_pg+triatt_tail_zt+triatt_tail_free+triatt_head_groups+triatt_pack_grid+triatt_stream+ws_hsplit+ws_hsplit_mmred+ws_hsplit_wmc+ws_b8_plain+ws_l1acc+trimul_t1_big+trimul_t1_c256+trimul_t1_il4+trimul_t2_wmc+dit_adaln_m5+dit_mask_mcast+dit_hifi2+dit_kv_res+pz_rows_dev+small_mm+atom_frame+trimul_bres_hifi2+trimul_gin_hifi2+trimul_t1_wstream"
LOG="$OUT/hostprof2_c${CHIP}.log"
for arm in cand base; do
  for s in 1 8; do
    echo "=== START $(date -u +%FT%TZ) chip=$CHIP arm=$arm samples=$s sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
    if [ "$arm" = cand ]; then
      timeout 3600 "$PY" perf/bxf_ddev2/subprof.py --out "$OUT/subprof_${arm}_s${s}_c${CHIP}.json" \
          --size 512 --target cdk2x2 --samples "$s" --fast --levers="$WS" >> "$LOG" 2>&1
    else
      timeout 3600 "$PY" perf/bxf_ddev2/subprof.py --out "$OUT/subprof_${arm}_s${s}_c${CHIP}.json" \
          --size 512 --target cdk2x2 --samples "$s" --fast >> "$LOG" 2>&1
    fi
    rc=$?
    echo "=== END $(date -u +%FT%TZ) rc=$rc chip=$CHIP arm=$arm samples=$s ===" >> "$LOG"
  done
done
echo "=== DONE $(date -u +%FT%TZ) chip=$CHIP ===" >> "$LOG"
