#!/bin/bash
# bxf-of3: finish the s512 FAST test arm on qb1 card 2 (its base, s512-fbase-qb1, is complete there on
# tree 2d6a02f93). The first driver gave up after three 120 s lease waits while kestrel-wc-sdpa34 held
# the card. This one keeps refilling only the missing inputs until the arm is whole (16 passes max).
G=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/grade
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3
cd $WT || exit 3
[ "$(hostname)" = "tt-quietbox" ] || exit 4
S512=9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,9LLG_512,28VJ_512,9HL2_512,9DBP_512,9PCQ_512
T="+ref_memo,+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
TF="$T,+ws_lut2,+dit_hifi2,+dit_sdpa_rd,+dit_kv_res,+dit_kl1"
log() { echo "$(date -u +%FT%TZ) $*" >> $G/runs_qb1.txt; }
log "qb1 ftest driver, tree $(git rev-parse --short HEAD) dirty=$(git status --porcelain tt_bio perf/spd | wc -l)"
for pass in $(seq 1 16); do
  miss=$(python3 $G/grade_gaps.py $G --inputs $S512 | awk '$1=="s512-ftest-qb1" {print $4}')
  miss=${miss#short=}
  [ -z "$miss" -o "$miss" = "-" ] && { log "s512-ftest-qb1 complete"; break; }
  log "pass $pass: s512-ftest-qb1 missing $miss"
  PYTHONPATH=$WT $PY perf/spd/bench.py --model openfold3 --out $G/s512-ftest-qb1/c2 --chip 2 \
      --arm "ftest:fast:L=$TF" --inputs "$miss" --seed 101 --warm 3 >> $G/s512-ftest-qb1.log 2>&1
  rc=$?; log "pass $pass rc=$rc"
  [ $rc -ne 0 ] && sleep 180
done
log "QB1 FTEST DONE"
