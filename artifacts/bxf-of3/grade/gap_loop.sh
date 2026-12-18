#!/bin/bash
# bxf-of3: keep refilling the qb2 card-2 grade arms until they are complete.
# Card 2 has taken two SIGBUSes (07:12Z s11-fbase, 07:28Z s11-ftest), each at a fresh input and each
# leaving a short arm that the driver does not retry, so one refill pass is not enough. This runs only
# when no bench.py of this row is on card 2, fills the first short arm, and stops when none are short
# (or after 20 passes / 8 h, so it cannot become a corpse poller).
G=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/grade
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
T="+ref_memo,+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
TF="$T,+ws_lut2,+dit_hifi2,+dit_sdpa_rd,+dit_kv_res,+dit_kl1"
declare -A SPEC=( [s11-fbase]="fbase:fast" [s11-ftest]="ftest:fast:L=$TF" [s11-nbase]="nbase" [s11-ntest]="ntest:L=$T" )
log() { echo "$(date -u +%FT%TZ) gaploop: $*" >> $G/coord.log; }
cd $WT || exit 3
[ "$(hostname)" = "tt-quietbox2" ] || exit 4
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3
END=$(( $(date +%s) + 28800 ))
for pass in $(seq 1 20); do
  [ "$(date +%s)" -gt "$END" ] && { log "8 h budget spent, stopping"; break; }
  if pgrep -f "bench.py --model openfold3 --out $G/s11-" > /dev/null || pgrep -f fold_timeline.py > /dev/null; then
    sleep 300; continue
  fi
  line=$(python3 perf/bxf_of3/grade_gaps.py "$G" --inputs "$S11" | awk '$1 ~ /^s11-/ && $4 != "short=-" {print $1, $4; exit}')
  [ -z "$line" ] && { log "all s11 arms complete after $((pass-1)) passes"; break; }
  arm=${line%% *}; miss=${line##*short=}
  log "pass $pass: $arm missing $miss"
  PYTHONPATH=$WT $PY perf/spd/bench.py --model openfold3 --out "$G/$arm/c2" --chip 2 \
      --arm "${SPEC[$arm]}" --inputs "$miss" --seed 101 --warm 3 >> "$G/$arm.log" 2>&1
  log "pass $pass: $arm rc=$?"
  sleep 30
done
log "GAPLOOP DONE"
