#!/bin/bash
# rfn-trimul run1 (pricing on main, no code change): the triangle multiplication's three programs at 512 as the
# RFD4 trunk runs them, split by stage skips, and the one triangle lever Blackhole has never timed.
#   t1      standalone T1 (PSIG, B8, G8, FG, bfp8 weights and z, HiFi2): real, compute only (ABL 112), data movement
#           only (527), layer_norm statistics skipped (1024) and compute only without them (1136); then compute only
#           with one stage skipped: layer_norm (113), g_out matmul (114), [a | b] matmuls (116), both matmuls (118),
#           gate multiply (120), gate sigmoid (624). 118 is T1's compute that is not a matmul. 512 / 384
#   tail    the T2CM tail as main runs it: real, no stage reads (dm 2), compute only (dm 15), data movement only
#           (abl 91), no sigmoid and no g / z reads (abl 16, dm 4), 512 / 384
#   bmm     bmm_res at 512 x 256 channels, bfp8 a / b, HiFi2, plain and transpose_a: real, no matmul (1), no write (2)
#   abN     paired traced trunk at N, RFD4's served set against the set plus trimul_t1_stats, 30 interleaved reps
#   bash perf/rfd4/trimul/run1.sh <chip> <outdir> [legs]      (run from a snapshot tree with .sha)
set -u
N=$1; R=$2; WT=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$HOME/tt-bio-dev/env/bin/python; BOOK="python3 $HOME/spd/feed/book.py"; OWN=rfn-trimul
mkdir -p $R; R=$(cd $R && pwd); cd $WT
export TT_VISIBLE_DEVICES=$N TT_BIO_LEASE_CARDS=$N TT_BIO_LEASE_HOLDER=worker:$OWN PYTHONPATH=$WT:$WT/perf
stamp() { echo "$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)" >> $R/done; }
NOTE="rfn-trimul RFD4 triangle op table 512 + stats lever ABAB, timing, one chip"
stamp "booked $($BOOK add $OWN $N ${HOLD_S:-3600} --note "$NOTE")"
DEADLINE=$(( $(date +%s) + ${WAIT_S:-14400} ))
until [ "$($BOOK active $N 2>/dev/null)" = $OWN ]; do
  [ $(date +%s) -gt $DEADLINE ] && { stamp "no window by the deadline"; exit 4; }
  $BOOK add $OWN $N ${HOLD_S:-3600} --note "$NOTE" > /dev/null; sleep 60
done
exec 9>"$HOME/spd_qb2_chip$N.lock"; flock -w 1800 9 || { stamp "flock timeout"; exit 3; }
while fuser "/dev/tenstorrent/$N" > /dev/null 2>&1; do sleep 20; done
stamp "start chip $N tree $(cat .sha 2>/dev/null)"
B=$($PY -c "from tt_bio.rfd4.trunk import NORMAL_LEVERS as L; print(','.join(sorted(L)))")
for leg in ${3:-ab512 t1 tail bmm ab256}; do
  case $leg in
    t1) timeout 1000 $PY perf/spd_trimul/in_t1.py --c 384 --hidden 256 --w8 --z8 --no-mask --reps 20 --fid HiFi2 \
          --set T1_PSIG=1,T1_B8=1,T1_G8=1,T1_FG=1 --ns 512,384 --abl 112,527,1024,1136,113,114,116,118,120,624 --out $R/t1.jsonl ;;
    tail) timeout 600 $PY perf/rfd4/g512/tail.py --ns 512,384 --rounds 2 \
          --legs "dm=2;dm=15;abl=91;abl=16,dm=4" --out $R/tail.jsonl ;;
    bmm) for tr in none a; do
           timeout 400 $PY perf/spd/af2_trimul_bmm_sweep.py --res --no-reuse2 --sizes 512 --channels 256 \
             --dtype bfp8 --fid HiFi2 --transpose $tr --abl 1,2 --out $R/bmm-$tr.json
         done ;;
    ab*) n=${leg#ab}
      TT_BIO_TRACE_REGION_MB=512 timeout 900 $PY perf/rfd4/bfp8/stack_ab.py --weights $HOME/rfd4-bundle \
        --out $R/$leg.json --n $n --reps 30 --base $B --levers +trimul_t1_stats ;;
  esac > $R/$leg.log 2>&1
  stamp "$leg rc=$?"
done
exec 9>&-; $BOOK rm $OWN
stamp ALLDONE
