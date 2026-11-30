#!/bin/bash
# smallsites on one booked qb2 chip: the stage probe, the pass-start cast (trunk.BIAS_Z8) paired against the same
# tree with it off (ab), and the fused pair bias against the graded set (fuse): traced trunk, 30 reps. choist and
# carry are rfn-wh-token's token-track lever and its bf16 carry of s, pbuild is its pair build gather against the
# kernels in $OLDK (a main tree's tt_bio/kernels/pair_build): copy this script into a snapshot of that branch.
# Run it from a snapshot of the tree (git archive into ~/scratch), never the live worktree.
#   bash perf/rfd4/smallsites/run1.sh <chip> <outdir> [legs] [booking owner]
set -u
N=$1; R=$2; WT=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$HOME/tt-bio-dev/env/bin/python; BOOK="python3 $HOME/spd/feed/book.py"; OWN=${4:-rfn-smallsites}
mkdir -p $R; R=$(cd $R && pwd); cd $WT
export TT_VISIBLE_DEVICES=$N TT_BIO_LEASE_CARDS=$N TT_BIO_LEASE_HOLDER=worker:rfn-smallsites PYTHONPATH=$WT:$WT/perf
stamp() { echo "$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)" >> $R/done; }
NOTE="rfn-smallsites RFD4 small-site probe + cast A/B 128-512, timing, one chip"
LOCK="$HOME/spd_qb2_chip$N.lock"
hold() {   # wait for our window on the chip, then its flock. `add` while waiting only ever moves the start earlier
  until [ "$($BOOK active $N 2>/dev/null)" = $OWN ]; do $BOOK add $OWN $N ${HOLD_S:-2400} --note "$NOTE" > /dev/null; sleep 60; done
  exec 9>"$LOCK"; flock -w 7200 9 || { stamp "flock timeout"; exit 3; }
  while fuser "/dev/tenstorrent/$N" > /dev/null 2>&1; do sleep 20; done
}
hold
stamp "start chip $N tree $(cat TREE 2>/dev/null)"
B=$($PY -c "from tt_bio.rfd4.trunk import NORMAL_LEVERS as L; print(','.join(sorted(L)))" 2>/dev/null | tail -1)
ab() {   # leg n batch levers [base-set] [base levers]: the paired traced trunk, `levers` against the graded set
  # timed: under the box's benchlock so RFN rows do not time against each other. qb2 is never quiet (grades on the
  # other chips), so the quiet wait is short and the leg log and the load stamp carry what it ran beside
  TT_BIO_TRACE_REGION_MB=512 BENCHLOCK_WAIT_S=1200 BENCHLOCK_LOAD_WAIT_S=30 \
    $HOME/.coworker/scripts/benchlock.sh $OWN -- timeout 900 $PY perf/rfd4/bfp8/stack_ab.py --weights $HOME/rfd4-bundle \
    --out $R/$1.json --n $2 --batch $3 --reps 30 --base ${6:-$B} --levers "$4" ${5:+--base-set "$5"}
}
pbuild() {   # leg n batch: the pair build program by stage on this tree's kernels and on $OLDK's, then whole designs
  S="$PY perf/rfd4/e2e/pair_build_stages.py --n $2 --batch $3"
  timeout 600 $S --only full nogather floor --out $R/$1-new.json &&
  timeout 600 $S --only full --kernels $OLDK --out $R/$1-old.json &&
  timeout 1500 $PY perf/rfd4/e2e/host_idle.py --spec $HOME/rfd4-inputs/pdl1-$2.yaml --weights $HOME/rfd4-bundle \
    --out $R/$1-designs --designs 2 --batch $3 --ab gather 3 --old-kernels $OLDK
}
Z8="rfd4.trunk.BIAS_Z8=False"; F="$B,pair_bias_fuse"
H4=$(echo "$B" | sed 's/pair_block_hifi2,//')   # the transition at the trunk's fidelity, which the bias program runs at
for leg in ${3:-probe ab512b1 ab256b8 ab128b32}; do   # a leg is <kind><n>b<batch>, or probe
  # the arbiter is reread before every leg: a booking that was moved or has run out gives the chip back here
  [ "$($BOOK active $N 2>/dev/null)" = $OWN ] || { exec 9>&-; stamp "window gone before $leg, rebooking"; hold; stamp "resume $leg"; }
  kind=${leg%%[0-9]*}; nb=${leg#$kind}; n=${nb%b*}; b=${nb#*b}
  case $kind in
    probe) timeout 600 $PY perf/rfd4/smallsites/probe.py --out $R/probe.json ;;
    ab) ab $leg $n $b "$B" $Z8 ;;
    fuse) ab $leg $n $b "$F" ;;   # the bias fused into the pair transition (Blackhole: WS_PB_PAIR)
    choist) ab $leg $n $b "$B,tok_choist" ;;
    carry) ab $leg $n $b "$B" "rfd4.trunk.CARRY_LOW=False" ;;
    rz) ab $leg $n $b "$B" "rfd4.trunk.RECYCLE_Z8=False" ;;   # the recycle projection reading the bfp8 norm output
    tokskip) ab $leg $n $b "$B" "rfd4.trunk.TrunkBlock.__call__=lambda self, x, *a, low=None, carry=False, **k: (low is not None and ttnn.deallocate(low), (ttnn.clone(x), ttnn.typecast(x, self.dtype)) if carry else ttnn.clone(x))[1]" ;;   # stack - base = the token track (z differs by design)
    fuseh) ab $leg $n $b "$H4,pair_bias_fuse" "" "$H4" ;;   # the bias fusion alone: both arms' bias at one fidelity
    pbuild) pbuild $leg $n $b ;;
    *) echo "unknown leg $leg"; false ;;
  esac > $R/$leg.log 2>&1
  rc=$?; stamp "$leg rc=$rc"
  [ $rc = 0 ] || case $leg in fuse*|choist*|pbuild*) break ;; esac   # a new kernel that failed once is not retried on a shared chip
done
exec 9>&-; $BOOK rm $OWN
stamp ALLDONE
