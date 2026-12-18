#!/bin/bash
# bxf-of3: grade the replay-floor stack against the shipped sets on both accuracy sets (11-set + _512 set),
# (+ref_memo: one reference conformer per residue type, host featurisation, not bit-exact)
# seed 101 + 3 warm (101-104), qb2 card 2. Accuracy only, untimed, no benchlock.
#   fast:   base = shipped --fast ; test = + trunk stack + DiT (dit_hifi2, dit_sdpa_rd, dit_kv_res, dit_kl1)
#   normal: base = shipped normal ; test = + trunk stack without ws_lut2 (its normal JIT path is broken on BH)
G=/home/ttuser/.coworker/wt/bxf-of3/artifacts/bxf-of3/grade
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3
cd $WT
echo "$(date -u +%FT%TZ) tree $(git rev-parse --short HEAD) dirty=$(git status --porcelain tt_bio perf/spd | wc -l)" >> $G/runs.txt
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
S512=$(echo $S11 | sed "s/,/_512,/g; s/$/_512/")
T="+ref_memo,+triatt_sdpa_tail,+triatt_sdpa_f32s,+triatt_k1,+triatt_tail_t_pipe,+pair_trans_pb,+ws_resid,+transition_b8,+pair_ln,-trimul_t2cm,+pair_x8t,+trimul_x8,+trimul_t1_psig,+trimul_t2_psig,+trimul_t1_hrr,+trimul_bres_bh,+trimul_gin_hifi2_sn,+opm_b8"
TF="$T,+ws_lut2,+dit_hifi2,+dit_sdpa_rd,+dit_kv_res,+dit_kl1"
arm() { # outdir armspec inputs
  for attempt in 1 2 3; do
    echo "$(date -u +%FT%TZ) start $1 $2 attempt=$attempt" >> $G/runs.txt
    PYTHONPATH=$WT $PY perf/spd/bench.py --model openfold3 --out $G/$1/c2 --chip 2 --arm "$2" \
        --inputs "$3" --seed 101 --warm 3 >> $G/$1.log 2>&1
    local rc=$?
    echo "$(date -u +%FT%TZ) end $1 rc=$rc" >> $G/runs.txt
    tail -50 $G/$1.log | grep -q DeviceInUseError || break
    sleep 120
  done
}
arm s11-fbase "fbase:fast"        "$S11"
arm s11-ftest "ftest:fast:L=$TF"  "$S11"
arm s11-nbase "nbase"             "$S11"
arm s11-ntest "ntest:L=$T"        "$S11"
arm s512-fbase "fbase:fast"       "$S512"
arm s512-ftest "ftest:fast:L=$TF" "$S512"
arm s512-nbase "nbase"            "$S512"
arm s512-ntest "ntest:L=$T"       "$S512"
echo "$(date -u +%FT%TZ) ALL DONE" >> $G/runs.txt
