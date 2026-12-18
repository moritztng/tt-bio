#!/bin/bash
# bxf-of3 pass 9: everything owed on card 2, ONE process at a time. Replaces timeline_run.sh + lut2n_run.sh,
# which were opening card 2 while gap_loop.sh's refills held it and lost each arm to a 120 s lease wait.
# Order: wait for the s11 refills -> fold stage timeline (4 arms) -> dit_shoist price on the diffusion floor
# -> normal ws_lut2 on the trunk floor -> idle 22 min hold (does card 2 die at ~15 min with no fold?).
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3; PY=/home/ttuser/tt-bio-dev/env/bin/python3; CARD=2
A=$WT/artifacts/bxf-of3; LOG=$A/chain9.log; cd "$WT" || exit 1
[ "$(hostname)" = "tt-quietbox2" ] || exit 4
echo $$ > $A/chain9.pid
lg () { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
lg "waiting for gap_loop (1547589) and any s11 bench"
while kill -0 1547589 2>/dev/null || pgrep -f "bench.py --model openfold3 --out $A/grade/s11-" >/dev/null; do sleep 30; done
dev () { env TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3 "$@"; }
S="+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
DF="+dit_hifi2,+dit_sdpa_rd,+dit_kv_res,+dit_kl1"; DN="+dit_sdpa_rd,+dit_kv_res,+dit_kl1"
SF="+ref_memo,$S,+ws_lut2,$DF"; SN="+ref_memo,$S"
tl () { lg "timeline $1 $3"; dev TT_BIO_LEVERS="$2" timeout 900 "$PY" perf/bxf_of3/fold_timeline.py $3 --out "$A/timeline/$1.json" >> "$LOG" 2>&1; lg "rc=$? timeline $1"; }
tl base_normal "" ""
tl base_fast "" --fast
tl stack_fast "$SF" --fast
tl stack_normal "$SN" ""
fl () { lg "floor $1 $3"; dev TT_BIO_LEVERS="+of3_trunk_trace,$2" TT_BIO_TRACE_REGION_MB=192 timeout 600 "$PY" perf/bxf_of3/trunk_devtime.py $3 $4 --out "$A/devtime/$1.json" >> "$LOG" 2>&1; lg "rc=$? floor $1"; }
fl dit_f_shoist   "$S,+ws_lut2,$DF,+dit_shoist" --fast "--n 3 --diffusion"
fl dit_f_noshoist_r "$S,+ws_lut2,$DF"         --fast "--n 3 --diffusion"
fl dit_n_shoist   "$S,$DN,+dit_shoist"        ""     "--n 3 --diffusion"
fl dit_n_noshoist_r "$S,$DN"                  ""     "--n 3 --diffusion"
fl stack_normal_r    "$S"          "" "--n 8"
fl stack_normal_lut2 "$S,+ws_lut2" "" "--n 8"
lg "idle hold card $CARD"
dev timeout 1500 "$PY" perf/bxf_of3/card_hold.py --minutes 22 --out "$A/card2_hold.jsonl" >> "$LOG" 2>&1
lg "rc=$? idle hold"
lg "ALL DONE"
