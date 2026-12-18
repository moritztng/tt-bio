#!/bin/bash
# bxf-of3 qb2 coordinator, started 07:3xZ.
# 1. The s512 FAST pair moved to qb1 logical card 2 (base and test on one box), so kill the qb2
#    chain s512-fbase / s512-ftest arms the moment they start: bench.py exits non-zero, grade.sh
#    sees no DeviceInUseError and advances to the next arm, which is the s512 NORMAL pair.
# 2. When the grade chain and the timeline chain are both gone, re-run the reps lost to the 07:12Z
#    SIGBUS (s11-fbase died at 26 of 44 and was not retried), untimed, same box, same card.
G=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/grade
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
S512=$(echo $S11 | sed 's/,/_512,/g; s/$/_512/')
T="+ref_memo,+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
TF="$T,+ws_lut2,+dit_hifi2,+dit_sdpa_rd,+dit_kv_res,+dit_kl1"
log() { echo "$(date -u +%FT%TZ) coord: $*" >> $G/coord.log; }
cd $WT || exit 3
[ "$(hostname)" = "tt-quietbox2" ] || exit 4
log "started, watching for the s512 fast arms and for grade/timeline to end"
while kill -0 847508 2>/dev/null || kill -0 933473 2>/dev/null; do
  for want in s512-fbase s512-ftest; do
    for pid in $(pgrep -f "bench.py --model openfold3 --out $G/$want/c2"); do
      log "killing $want bench pid $pid (that pair runs on qb1)"
      kill -TERM "$pid"; sleep 20; kill -0 "$pid" 2>/dev/null && kill -KILL "$pid"
    done
  done
  sleep 30
done
log "grade + timeline chains are gone; filling gaps"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3
fill() { # armdir armspec inputlist
  local miss
  miss=$(python3 perf/bxf_of3/grade_gaps.py "$G" --inputs "$3" | awk -v a="$1" '$1==a {print $4}' | tr -d '\n')
  miss=${miss#short=}
  if [ -z "$miss" ] || [ "$miss" = "-" ]; then log "$1 complete"; return; fi
  log "$1 refilling $miss"
  PYTHONPATH=$WT $PY perf/spd/bench.py --model openfold3 --out "$G/$1/c2" --chip 2 --arm "$2" \
      --inputs "$miss" --seed 101 --warm 3 >> "$G/$1.log" 2>&1
  log "$1 refill rc=$?"
}
fill s11-fbase "fbase:fast"       "$S11"
fill s11-ftest "ftest:fast:L=$TF" "$S11"
fill s11-nbase "nbase"            "$S11"
fill s11-ntest "ntest:L=$T"       "$S11"
fill s512-nbase "nbase"           "$S512"
fill s512-ntest "ntest:L=$T"      "$S512"
log "COORD DONE"
