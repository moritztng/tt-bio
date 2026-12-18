#!/bin/bash
# bxf-of3 pass 7: rank the trunk lever groups on the Pairformer replay floor (device time, no lock).
# Fast mode, each group on top of --fast; baseline is devtime/trunk_fast.json (0.6885 s a pass @ 1337).
# Stops as soon as bh_screen2 wins the benchlock, so it never holds card 2 against the timed screen.
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3; PY=/home/ttuser/tt-bio-dev/env/bin/python3; CARD=2
OUT=$WT/artifacts/bxf-of3/devtime; LOG=$OUT/rank.log; cd "$WT" || exit 1
while read -r name spec; do
  grep -q "BH screen starting" artifacts/bxf-of3/bh_screen2/run.log && { echo "screen has the lock, stopping before $name" >> "$LOG"; exit 0; }
  echo "=== $(date -u +%FT%TZ) $name $spec" >> "$LOG"
  env TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      TT_BIO_LEVERS="+of3_trunk_trace,$spec" TT_BIO_TRACE_REGION_MB=192 \
    timeout 600 "$PY" perf/bxf_of3/trunk_devtime.py --fast --out "$OUT/rank_$name.json" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $name" >> "$LOG"
done <<ARMS
f_triatt_tail +triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe
f_triatt_lofi +triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+triatt_lofi_sn
f_trans_pb +pair_trans_pb,+ws_lut2,+ws_resid,+transition_b8,+pair_ln
f_trimul_t12 +trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_t2fold,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8
f_trimul_x8 -trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8
ARMS
echo "ALL DONE $(date -u +%FT%TZ)" >> "$LOG"
