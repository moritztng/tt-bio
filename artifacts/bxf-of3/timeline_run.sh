#!/bin/bash
# bxf-of3 pass 8: per-stage card-idle budget of the page fold (fold_timeline.py), then the dit_shoist
# L1-refusal repro. Untimed attribution, no lock. Waits for the accuracy grade (grade/pid) to release card 2.
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3; PY=/home/ttuser/tt-bio-dev/env/bin/python3; CARD=2
OUT=$WT/artifacts/bxf-of3/timeline; LOG=$OUT/run.log; mkdir -p "$OUT"; cd "$WT" || exit 1
while kill -0 "$(cat $WT/artifacts/bxf-of3/grade/pid)" 2>/dev/null; do sleep 30; done
S="+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
SF="+ref_memo,$S,+ws_lut2,+dit_hifi2,+dit_sdpa_rd,+dit_kv_res,+dit_kl1"; SN="+ref_memo,$S"
dev () { env TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3 "$@"; }
run () {  # tag levers mode
  echo "=== $(date -u +%FT%TZ) $1 $3 L=$2" >> "$LOG"
  dev TT_BIO_LEVERS="$2" timeout 900 "$PY" perf/bxf_of3/fold_timeline.py $3 --out "$OUT/$1.json" >> "$LOG" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $1" >> "$LOG"
}
run base_normal "" ""
run base_fast "" --fast
run stack_fast "$SF" --fast
run stack_normal "$SN" ""
for L in "+dit_shoist,-dit_l1" "+dit_shoist"; do
  t=shoist_${L//[^a-z0-9]/_}
  echo "=== $(date -u +%FT%TZ) $t" >> "$LOG"
  dev TT_BIO_LEVERS="$L" timeout 600 "$PY" perf/bxf_of3/bh_screen.py --one --fast --repeat 1 --name "$t" \
      --out "$OUT/$t.json" >> "$OUT/$t.log" 2>&1
  echo "=== rc=$? $(date -u +%FT%TZ) $t" >> "$LOG"
done
echo "ALL DONE $(date -u +%FT%TZ)" >> "$LOG"
