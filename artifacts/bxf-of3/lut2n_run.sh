#!/bin/bash
# bxf-of3 pass 8b: normal-mode ws_lut2 after the sigmoid_poly.hpp guard fix: does it JIT, and what does it buy
# on the trunk replay floor (normal stack vs normal stack + ws_lut2)? No lock. Waits for timeline_run.sh.
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3; PY=/home/ttuser/tt-bio-dev/env/bin/python3; CARD=2
OUT=$WT/artifacts/bxf-of3/devtime; LOG=$OUT/lut2n.log; cd "$WT" || exit 1
while kill -0 "$(cat $WT/artifacts/bxf-of3/timeline/pid)" 2>/dev/null; do sleep 30; done
S="+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
for arm in "stack_normal_r:$S" "stack_normal_lut2:$S,+ws_lut2"; do
  tag=${arm%%:*}; L=${arm#*:}
  echo "=== $(date -u +%FT%TZ) $tag" >> "$LOG"
  env TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      TT_BIO_LEVERS="+of3_trunk_trace,$L" TT_BIO_TRACE_REGION_MB=192 \
    timeout 600 "$PY" perf/bxf_of3/trunk_devtime.py --n 8 --out "$OUT/$tag.json" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $tag" >> "$LOG"
done
echo "ALL DONE $(date -u +%FT%TZ)" >> "$LOG"
