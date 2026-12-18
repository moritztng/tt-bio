#!/bin/bash
# bxf-of3: the s512 NORMAL pair of the accuracy grade on qb2 logical card 3 (idle, untimed, so the
# card-3 clock guard does not apply). Base and test stay on one chip. qb2 card 2 keeps the s11 pairs,
# qb1 card 2 has the s512 fast pair.
G=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/grade
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=2,3 TT_BIO_LEASE_HOLDER=worker:bxf-of3
cd $WT || exit 3
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
S512=$(echo $S11 | sed 's/,/_512,/g; s/$/_512/')
T="+ref_memo,+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
echo "$(date -u +%FT%TZ) c3 tree $(git rev-parse --short HEAD)" >> $G/runs_c3.txt
arm() {
  for attempt in 1 2 3; do
    echo "$(date -u +%FT%TZ) start $1 attempt=$attempt" >> $G/runs_c3.txt
    PYTHONPATH=$WT $PY perf/spd/bench.py --model openfold3 --out $G/$1/c3 --chip 3 --arm "$2" \
        --inputs "$3" --seed 101 --warm 3 >> $G/$1.log 2>&1
    local rc=$?
    echo "$(date -u +%FT%TZ) end $1 rc=$rc" >> $G/runs_c3.txt
    [ $rc -eq 0 ] && break
    sleep 60
  done
}
arm s512-nbase-c3 "nbase"        "$S512"
arm s512-ntest-c3 "ntest:L=$T"   "$S512"
echo "$(date -u +%FT%TZ) C3 DONE" >> $G/runs_c3.txt
