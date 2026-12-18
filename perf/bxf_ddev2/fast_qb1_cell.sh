#!/usr/bin/env bash
# bxf-ddev2: the cross-box --fast cell on qb1 p150a card 0 (window 2026-12-18T19:01-20:01Z).
# Base, candidate (fastnk_b8_ws) and the pass-2 extra-lever stack are all measured in the SAME
# session, ABBA, and every leg reports absolute seconds: a bar is a number on one box in one load
# environment, never a portable constant (bxf-orchestrator 2026-12-18T18:4xZ).
#   fast_qb1_cell.sh            wait for the arbiter window, then run the legs under benchlock
#   fast_qb1_cell.sh legs       run the legs now (what benchlock invokes)
set -u
WT=/home/ttuser/.coworker/wt/bxf-ddev2
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/qb1cell
LOG=$OUT/run.log
BL=/home/ttuser/.coworker/scripts/benchlock.sh
CARDLOCK=/home/ttuser/spd_qb1_card0.lock
BOOK=/home/ttuser/spd/feed/book.py
WIN_END=1797624731            # 2026-12-18T20:12:11Z, re-read from windows.tsv below (a release leg moves it)
WINDOWS=/home/ttuser/spd/feed/windows.tsv
OWNER=fleet-bxf-ddev2
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_OPENDDE_V2=/home/ttuser/conf/kestrel/drop/opendde_v2_rc_bf16.pt
export TT_METAL_CACHE=$WT/.metal-cache-qb1c0 PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p "$TT_METAL_CACHE"

WS="-ws_chain-ws_ln+triatt_sdpa_tail+triatt_tail_wmc+triatt_tail_t_pipe+triatt_tail_pg+triatt_tail_zt+triatt_tail_free+triatt_head_groups+triatt_pack_grid+triatt_stream+ws_hsplit+ws_hsplit_mmred+ws_hsplit_wmc+ws_b8_plain+ws_l1acc+trimul_t1_big+trimul_t1_c256+trimul_t1_il4+trimul_t2_wmc+dit_adaln_m5+dit_mask_mcast+dit_hifi2+dit_kv_res+pz_rows_dev+small_mm+atom_frame+trimul_bres_hifi2+trimul_gin_hifi2+trimul_t1_wstream"
APB="+apb_qkvg+apb_qkvf_bf16+apb_cat+pwa_heads"
DIT="+dit_w8+dit_act_l1+dit_act_l1_tok+dit_bias8+dit_cond_l1+dit_cond_l1_b1+dit_cond_sh8+dit_cond_hifi2+dit_qkvf_h2+dit_sdpa_rd+dit_qsplit+dit_sig_bf16+dit_sig_cons+atom_adaln32+atom_kvw+atom_mod+atom_trans_gres"
STACK="${WS}+triatt_lofi${APB}${DIT}"

log(){ echo "$*" >> "$LOG"; }

# The arbiter moves a booking when a release leg takes the card, so read the end afresh every time.
win_end(){ local e; e=$(awk -F'\t' -v o="$OWNER" '$3==o && $4 ~ /(^|,)0(,|$)/ {print $2}' "$WINDOWS" 2>/dev/null | tail -1); case "$e" in ''|*[!0-9]*) echo "$WIN_END" ;; *) echo "$e" ;; esac; }

run_one(){
  local tag=$1 lv=$2 rem rc
  rem=$(( $(win_end) - $(date +%s) ))
  if [ "$rem" -lt 420 ]; then log "=== SKIP $tag: ${rem}s left in window ==="; return 0; fi
  log "=== START $(date -u +%FT%TZ) tag=$tag rem=${rem}s load=$(cat /proc/loadavg) sha=$(git rev-parse --short HEAD) ==="
  if [ -z "$lv" ]; then
    flock "$CARDLOCK" timeout 1200 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/$tag" \
        --chip 0 --arm "${tag}:fast" --inputs 9TH6_512 --seed 101 --warm 3 --samples 1 \
        --data /home/ttuser/spd-data >> "$LOG" 2>&1
  else
    flock "$CARDLOCK" timeout 1200 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/$tag" \
        --chip 0 --arm "${tag}:fast:L=${lv}" --inputs 9TH6_512 --seed 101 --warm 3 --samples 1 \
        --data /home/ttuser/spd-data >> "$LOG" 2>&1
  fi
  rc=$?
  log "=== END $(date -u +%FT%TZ) rc=$rc tag=$tag load=$(cat /proc/loadavg) ==="
}

run_legs(){
  log "=== LEGS BEGIN $(date -u +%FT%TZ) cotenant=${COTENANT:-0} load=$(cat /proc/loadavg) ==="
  run_one l1_base  ""
  run_one l2_cand  "$WS"
  run_one l3_stack "$STACK"
  run_one l4_stack "$STACK"
  run_one l5_cand  "$WS"
  run_one l6_base  ""
  run_one l7_cand  "$WS"
  run_one l8_base  ""
  log "=== LEGS DONE $(date -u +%FT%TZ) ==="
}

if [ "${1:-}" = "legs" ]; then run_legs; exit 0; fi

log "=== WAIT FOR WINDOW $(date -u +%FT%TZ) load=$(cat /proc/loadavg) ==="
while :; do
  now=$(date +%s)
  if [ "$now" -ge "$(win_end)" ]; then log "=== VOID: window closed before the arbiter named us ==="; exit 3; fi
  holder=$(python3 "$BOOK" active 0 2>/dev/null || true)
  case "$holder" in
    *"$OWNER"*) log "=== WINDOW OPEN $(date -u +%FT%TZ) holder=$holder ==="; break ;;
    *) log "waiting $(date -u +%FT%TZ) holder=${holder:-none}"; sleep 30 ;;
  esac
done

BENCHLOCK_WAIT_S=1200 BENCHLOCK_LOAD_WAIT_S=240 "$BL" bxf-ddev2-qb1cell -- bash "$0" legs >> "$LOG" 2>&1
rc=$?
if [ "$rc" = "75" ]; then
  log "=== BENCHLOCK TIMED OUT at $(date -u +%FT%TZ): running CO-TENANT, paired-only, NOT a bar cell ==="
  COTENANT=1 run_legs
fi
log "=== CELL DONE $(date -u +%FT%TZ) rc=$rc ==="
