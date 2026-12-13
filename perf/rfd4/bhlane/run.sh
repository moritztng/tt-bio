#!/bin/bash
# rfn-bh-lane: the lane width of a batch of RFD4 designs on Blackhole, paired in whole designs, plus the stage skips
# of the triangle tail at 256 tokens b4 / b8. One chip of qb2, one booking a leg, the book read before every leg.
#   xN-D-A,B[,C]   lanes.py at N tokens: D designs a call as lanes of A against lanes of B (the last is the base)
#   dN-D-A,B       the same call with T1's a / b held bf16 at every width (lever trimul_t1b8 out), 2 reps: whether the
#                  digest moves with the lane itself or with the dtype the lane picks (t1_pair_free reads B x cores)
#   bN-D-A         lanes of A only, 2 reps, every design's digest written: the same leg on a p300c and a p150a from one
#                  tree says whether a design depends on the board (the board question, D-rfn-113)
#   sN-bB          stage skips of the tail inside the traced trunk pass at N tokens, batch B (stack_ab.py, one stage of
#                  compute_ln.cpp compiled out in the base arm, alternated with the real pass): T2_ABL bits 1 layer_norm,
#                  2 p GEMM, 8 epilogue, 16 sigmoid, 91 all compute. (real - skipped) / 14 calls is the stage, a call.
#   bash perf/rfd4/bhlane/run.sh <chip> <outdir> [legs]      (run from a snapshot tree with .sha)
set -u
N=$1; R=$2; WT=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$HOME/tt-bio-dev/env/bin/python; BOOK="python3 $HOME/spd/feed/book.py"; OWN=rfn-bh-lane; W=$HOME/rfd4-bundle
mkdir -p $R/specs; R=$(cd $R && pwd); cd $WT
export TT_VISIBLE_DEVICES=$N TT_BIO_LEASE_CARDS=$N TT_BIO_LEASE_HOLDER=worker:$OWN PYTHONPATH=$WT:$WT/perf
stamp() { echo "$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)" >> $R/done; }
DEADLINE=$(( $(date +%s) + ${WAIT_S:-28800} ))
window() {  # hold until our booking of $1 s has started and no owner matching $YIELD_TO holds any chip of the box
  local c fair
  while :; do
    [ $(date +%s) -gt $DEADLINE ] && return 1
    $BOOK add $OWN $N $1 --note "rfn-bh-lane RFD4 lane width A/B, whole designs, timing, one chip, leg $2" > /dev/null
    fair=; for c in 0 1 2 3; do fair+=$($BOOK active $c 2>/dev/null | grep -e "${YIELD_TO:-^$}"); done
    [ "$($BOOK active $N 2>/dev/null)" = $OWN ] && [ -z "$fair" ] && ! fuser /dev/tenstorrent/$N > /dev/null 2>&1 && return 0
    sleep 60
  done
}
spec() {  # the fair-protocol PD-L1 input at $1 tokens: 115 target residues and a binder of the rest
  [ -e $HOME/rfd4-inputs/pdl1-$1.yaml ] && { echo $HOME/rfd4-inputs/pdl1-$1.yaml; return; }
  cp -n $HOME/rfd4-inputs/5o45_cropped.cif.zst $R/specs/
  sed "s/256/$1/g; s/141/$(( $1 - 115 ))/g" $HOME/rfd4-inputs/pdl1-256.yaml > $R/specs/pdl1-$1.yaml
  echo $R/specs/pdl1-$1.yaml
}
B=$($PY -c "from tt_bio.rfd4.trunk import NORMAL_LEVERS as L; print(','.join(sorted(L)))")
for leg in ${3:-x256-8-8,4 s256-b4 s256-b8 x352-4-4,2,1 x320-10-5,2 x288-21-7,3 x512-2-2,1}; do
  [ -e $R/$leg.rc ] && continue
  IFS=- read -r n d w <<< "$leg"; n=${n#[a-z]}
  case $leg in
    x*) reps=${REPS:-$(case $n in 256) echo 20 ;; 288) echo 3 ;; 320) echo 4 ;; 352) echo 5 ;; *) echo 4 ;; esac)}
        hold=$(case $n in 256) echo 2400 ;; 288) echo 1500 ;; 320) echo 1300 ;; 352) echo 1300 ;; *) echo 900 ;; esac) ;;
    d*|b*) reps=2; hold=600 ;;
    s*) hold=1800 ;;
  esac
  window $hold $leg || { stamp "no window by the deadline at $leg"; break; }
  exec 9>"$HOME/spd_qb2_chip$N.lock"; flock -w 600 9 || { stamp "flock timeout at $leg"; break; }
  stamp "start $leg chip $N tree $(cat .sha 2>/dev/null)"
  case $leg in
    d*) TT_BIO_LEVERS=${B//trimul_t1b8,/} timeout $hold $PY perf/rfd4/bhlane/lanes.py --spec $(spec $n) --weights $W \
          --out $R/$leg.json --designs $d --widths $w --reps $reps ;;
    x*|b*) timeout $hold $PY perf/rfd4/bhlane/lanes.py --spec $(spec $n) --weights $W --out $R/$leg.json \
          --designs $d --widths $w --reps $reps ;;
    s*) b=${d#b}; mkdir -p $R/$leg
        while read -r tag abl; do
          [ -s $R/$leg/$tag.json ] && continue
          TT_BIO_TRACE_REGION_MB=1024 timeout 400 $PY perf/rfd4/bfp8/stack_ab.py --weights $W \
            --out $R/$leg/$tag.json --n $n --batch $b --reps 20 --base $B --levers $B --base-set "trimul_tail.T2_ABL=$abl"
        done <<'CELLS'
null 0
all_compute 91
ln 1
p_gemm 2
sigmoid 16
epilogue 8
ln_gemm_sigmoid 19
all_but_epilogue 83
CELLS
        ;;
  esac > $R/$leg.log 2>&1
  rc=$?; echo $rc > $R/$leg.rc; stamp "$leg rc=$rc"
  exec 9>&-; $BOOK rm $OWN > /dev/null
done
$BOOK rm $OWN > /dev/null 2>&1
stamp ALLDONE
