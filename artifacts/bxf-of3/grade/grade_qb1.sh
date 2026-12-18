#!/bin/bash
# bxf-of3: the s512 FAST pair of the accuracy grade, run on qb1 logical card 2 in parallel with qb2 card 2.
# Base and test of a pair always run on the SAME box (qb1 ttnn is py3.10, qb2 py3.12), so no comparison
# crosses boxes. qb2 keeps the s11 pairs and the s512 normal pair; its s512 fast arms are killed on start.
# Accuracy only, untimed, no benchlock.
G=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/grade
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3
cd $WT
echo "$(date -u +%FT%TZ) qb1 tree $(git rev-parse --short HEAD) dirty=$(git status --porcelain tt_bio perf/spd | wc -l)" >> $G/runs_qb1.txt
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
S512=$(echo $S11 | sed "s/,/_512,/g; s/$/_512/")
T="+ref_memo,+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
TF="$T,+ws_lut2,+dit_hifi2,+dit_sdpa_rd,+dit_kv_res,+dit_kl1"
arm() { # outdir armspec inputs
  for attempt in 1 2 3; do
    echo "$(date -u +%FT%TZ) start $1 $2 attempt=$attempt" >> $G/runs_qb1.txt
    PYTHONPATH=$WT $PY perf/spd/bench.py --model openfold3 --out $G/$1/c2 --chip 2 --arm "$2" \
        --inputs "$3" --seed 101 --warm 3 >> $G/$1.log 2>&1
    local rc=$?
    echo "$(date -u +%FT%TZ) end $1 rc=$rc" >> $G/runs_qb1.txt
    [ $rc -eq 0 ] && break      # qb2 pass: a SIGBUS mid-arm left 26 of 44 reps and was NOT retried
    sleep 60
  done
}
arm s512-fbase-qb1 "fbase:fast"        "$S512"
arm s512-ftest-qb1 "ftest:fast:L=$TF"  "$S512"
echo "$(date -u +%FT%TZ) QB1 DONE" >> $G/runs_qb1.txt
