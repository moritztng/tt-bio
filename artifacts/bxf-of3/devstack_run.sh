#!/bin/bash
# bxf-of3 pass 7b: the three trunk movers AS A STACK on the replay floor (no lock), plus the diffusion
# step device floor beside each. Normal drops ws_lut2: silu_lut2_tile is undeclared in the normal build.
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3; PY=/home/ttuser/tt-bio-dev/env/bin/python3; CARD=2
OUT=$WT/artifacts/bxf-of3/devtime; LOG=$OUT/stack.log; cd "$WT" || exit 1
S="+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_lut2,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
SN=${S/,+ws_lut2/}
run () {  # tag levers mode
  grep -q "BH screen starting" artifacts/bxf-of3/bh_screen2/run.log && { echo "screen has the lock, stopping" >> "$LOG"; return 0; }
  tag=$1; L=$2; m=$3
  echo "=== $(date -u +%FT%TZ) $tag $m" >> "$LOG"
  env TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      TT_BIO_LEVERS="+of3_trunk_trace${L:+,$L}" TT_BIO_TRACE_REGION_MB=192 \
    timeout 600 "$PY" perf/bxf_of3/trunk_devtime.py $m --diffusion --out "$OUT/$tag.json" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $tag" >> "$LOG"
}
run stack_normal "$SN" ""
run dit_base_fast "" --fast
run stack_fast_dif "$S" --fast
run dit_base_normal "" ""
echo "ALL DONE $(date -u +%FT%TZ)" >> "$LOG"
