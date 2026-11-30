#!/bin/bash
# rfn-bh-batch: the two batched G2 gate cells on Blackhole, 128 tokens b32 and 256 tokens b8 in lanes of 4.
# Arms differ in one thing, the contraction of a batched triangle call: `base` is RFD4's served set less
# `trimul_bres` (ttnn.matmul, what main runs at batch > 1, where bmm_res declined a batch), `l1` the served set on a
# tree where bmm_res takes [B, C, .., ..] (b[c] resident in L1). At batch 1 both are main.
#   test     tests/test_bmm_res_batch_hw.py: a batched bmm_res call is the per-design call, bit for bit
#   ocN-bB   per-op census of one depth-3 trunk call, each arm (every op between two syncs; shares, not a timing)
#   abN-bB   paired traced trunk at batch B, base against l1, interleaved reps (a loaded host does not move it)
#   dN-wW    whole designs at width W, l1 / base / l1 / base, AICLK sampled during every call
#   mN-wW    one design in two different batches at width W must come out the same (mates.py), each arm
#   xN-AvB   whole designs at width A against width B on main's route (base arm), B / A / B / A, 16 designs a call:
#            the lane question (256 b8 as two lanes of 4 or one lane of 8), self-contained on whatever chip runs it
#   fN       the fused route for ONE design below T1's floor: paired traced trunk at N tokens b1, base arm with
#            trimul_tail.MIN_N = N (T1, DRAM route, pair_tail), stack arm main's chain. Speedup < 1 means fused wins.
#   bash perf/rfd4/bhbatch/run.sh <chip> <outdir> [legs]      (run from a snapshot tree with .sha)
set -u
N=$1; R=$2; WT=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$HOME/tt-bio-dev/env/bin/python; BOOK="python3 $HOME/spd/feed/book.py"; OWN=rfn-bh-batch; W=$HOME/rfd4-bundle
mkdir -p $R; R=$(cd $R && pwd); cd $WT
export TT_VISIBLE_DEVICES=$N TT_BIO_LEASE_CARDS=$N TT_BIO_LEASE_HOLDER=worker:$OWN PYTHONPATH=$WT:$WT/perf
stamp() { echo "$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)" >> $R/done; }
NOTE="rfn-bh-batch RFD4 gate cells 128 b32 / 256 b8: per-site census + batched contraction A/B, timing, one chip"
stamp "booked $($BOOK add $OWN $N ${HOLD_S:-3000} --note "$NOTE")"
DEADLINE=$(( $(date +%s) + ${WAIT_S:-43200} ))
until [ "$($BOOK active $N 2>/dev/null)" = $OWN ]; do
  [ $(date +%s) -gt $DEADLINE ] && { stamp "no window by the deadline"; exit 4; }
  $BOOK add $OWN $N ${HOLD_S:-3000} --note "$NOTE" > /dev/null; sleep 60
done
exec 9>"$HOME/spd_qb2_chip$N.lock"; flock -w 1800 9 || { stamp "flock timeout"; exit 3; }
while fuser "/dev/tenstorrent/$N" > /dev/null 2>&1; do sleep 20; done
stamp "start chip $N tree $(cat .sha 2>/dev/null)"
L1=$($PY -c "from tt_bio.rfd4.trunk import NORMAL_LEVERS as L; print(','.join(sorted(L)))")
BASE=$($PY -c "from tt_bio.rfd4.trunk import NORMAL_LEVERS as L; print(','.join(sorted(L - {'trimul_bres'})))")
levers() { [ $1 = l1 ] && echo $L1 || echo $BASE; }
for leg in ${3:-test oc256-b4 oc128-b32 ab256-b4 ab128-b32 ab256-b8 ab128-b16 oc256-b8 oc256-b1 oc128-b1 \
                 f128 d256-w4 d128-w32 m256-w4 m128-w32}; do
  [ -e $R/$leg.rc ] && continue
  n=${leg%%-*}; n=${n#[a-z]}; n=${n#[a-z]}; b=${leg##*-[bw]}
  case $leg in
    test) timeout 900 $PY -m pytest -q -p no:cacheprovider -s tests/test_bmm_res_batch_hw.py ;;
    oc*) for arm in base l1; do
           [ $b = 1 ] && [ $arm = base ] && continue    # at batch 1 the arms differ only from 288 tokens up
           TT_BIO_LEVERS=$(levers $arm) timeout 900 $PY perf/rfd4/spdm/opcensus.py --weights $W --n $n --real $n \
             --batch $b --out $R/$leg-$arm.json || break
         done ;;
    ab*) TT_BIO_TRACE_REGION_MB=1024 timeout 1200 $PY perf/rfd4/bfp8/stack_ab.py --weights $W --out $R/$leg.json \
           --n $n --batch $b --reps ${REPS:-20} --base $BASE --levers $L1 ;;
    f*) n=${leg#f}
        TT_BIO_TRACE_REGION_MB=512 timeout 900 $PY perf/rfd4/bfp8/stack_ab.py --weights $W --out $R/$leg.json \
          --n $n --reps ${REPS:-20} --base $L1 --levers $L1 --base-set "trimul_tail.MIN_N=$n" ;;
    d*) d=$(( b < 8 ? 4 * b : b ))
        for arm in l1 base l1 base; do
          k=$(ls -d $R/$leg-$arm-* 2>/dev/null | wc -l)
          TT_BIO_LEVERS=$(levers $arm) timeout 1500 $PY perf/rfd4/b128/designs.py --spec $HOME/rfd4-inputs/pdl1-$n.yaml \
            --weights $W --out $R/$leg-$arm-$k --width $b --designs $d || break
        done ;;
    x*) w=${leg#*-}
        for b in ${w#*v} ${w%v*} ${w#*v} ${w%v*}; do
          k=$(ls -d $R/$leg-w$b-* 2>/dev/null | wc -l)
          TT_BIO_LEVERS=$BASE timeout 1500 $PY perf/rfd4/b128/designs.py --spec $HOME/rfd4-inputs/pdl1-$n.yaml \
            --weights $W --out $R/$leg-w$b-$k --width $b --designs 16 || break
        done ;;
    m*) for arm in base l1; do
          TT_BIO_LEVERS=$(levers $arm) timeout 1200 $PY perf/rfd4/bhbatch/mates.py --spec $HOME/rfd4-inputs/pdl1-$n.yaml \
            --weights $W --width $b --out $R/$leg-$arm.json
          echo "mates $arm rc=$?"
        done ;;
  esac > $R/$leg.log 2>&1
  rc=$?; echo $rc > $R/$leg.rc; stamp "$leg rc=$rc"
done
exec 9>&-; $BOOK rm $OWN
stamp ALLDONE
