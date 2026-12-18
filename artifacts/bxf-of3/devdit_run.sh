#!/bin/bash
# bxf-of3 pass 7c: DiT lever groups on the diffusion-step device floor, on top of the trunk stack (no lock).
# Waits for devstack_run.sh to finish so only one process opens card 2. Exits if bh_screen2 has the lock.
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3; PY=/home/ttuser/tt-bio-dev/env/bin/python3; CARD=2
OUT=$WT/artifacts/bxf-of3/devtime; LOG=$OUT/dit.log; cd "$WT" || exit 1
while kill -0 "$(cat $OUT/stack.pid)" 2>/dev/null; do sleep 10; done
S="+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_lut2,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
SN=${S/,+ws_lut2/}
run () {  # tag levers mode
  grep -q "BH screen starting" artifacts/bxf-of3/bh_screen2/run.log && { echo "screen has the lock, stopping" >> "$LOG"; return 0; }
  tag=$1; L=$2; m=$3
  echo "=== $(date -u +%FT%TZ) $tag $m" >> "$LOG"
  env TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      TT_BIO_LEVERS="+of3_trunk_trace,$L" TT_BIO_TRACE_REGION_MB=192 \
    timeout 600 "$PY" perf/bxf_of3/trunk_devtime.py $m --n 3 --diffusion --out "$OUT/$tag.json" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $tag" >> "$LOG"
}
run dit_f_shoist "$S,+dit_shoist" --fast
run dit_f_stack  "$S,+dit_shoist,+dit_hifi2,+dit_sdpa_rd,+dit_kv_res,+dit_kl1" --fast
run dit_n_shoist "$SN,+dit_shoist" ""
run dit_n_stack  "$SN,+dit_shoist,+dit_sdpa_rd,+dit_kv_res,+dit_kl1" ""
echo "ALL DONE $(date -u +%FT%TZ)" >> "$LOG"
