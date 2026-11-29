#!/bin/bash
# smallsites on one booked qb2 chip: the stage probe, the pass-start cast (trunk.BIAS_Z8) paired against the same
# tree with it off (ab*), and the fused pair bias against the graded set (fuse*): traced trunk, 30 reps, at 512 b1,
# 256 b8 and 128 b32. choist512 and carry512 are rfn-wh-token's token-track lever and its bf16 carry of s at 512 b1:
# copy this script into a snapshot of that branch.
# Run it from a snapshot of the tree (git archive into ~/scratch), never the live worktree.
#   bash perf/rfd4/smallsites/run1.sh <chip> <outdir> [legs] [booking owner]
set -u
N=$1; R=$2; WT=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$HOME/tt-bio-dev/env/bin/python; BOOK="python3 $HOME/spd/feed/book.py"; OWN=${4:-rfn-smallsites}
mkdir -p $R; R=$(cd $R && pwd); cd $WT
export TT_VISIBLE_DEVICES=$N TT_BIO_LEASE_CARDS=$N TT_BIO_LEASE_HOLDER=worker:rfn-smallsites PYTHONPATH=$WT:$WT/perf
stamp() { echo "$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)" >> $R/done; }
NOTE="rfn-smallsites RFD4 small-site probe + cast A/B 128-512, timing, one chip"
stamp "booked $($BOOK add $OWN $N ${HOLD_S:-2400} --note "$NOTE")"
until [ "$($BOOK active $N 2>/dev/null)" = $OWN ]; do $BOOK add $OWN $N ${HOLD_S:-2400} --note "$NOTE" > /dev/null; sleep 60; done
exec 9>"$HOME/spd_qb2_chip$N.lock"; flock -w 7200 9 || { stamp "flock timeout"; exit 3; }
while fuser "/dev/tenstorrent/$N" > /dev/null 2>&1; do sleep 20; done
stamp "start chip $N tree $(cat TREE 2>/dev/null)"
B=$($PY -c "from tt_bio.rfd4.trunk import NORMAL_LEVERS as L; print(','.join(sorted(L)))" 2>/dev/null | tail -1)
ab() {   # leg n batch levers [base-set]: the paired traced trunk, `levers` against the graded set
  TT_BIO_TRACE_REGION_MB=512 timeout 900 $PY perf/rfd4/bfp8/stack_ab.py --weights $HOME/rfd4-bundle \
    --out $R/$1.json --n $2 --batch $3 --reps 30 --base $B --levers "$4" ${5:+--base-set "$5"}
}
Z8="rfd4.trunk.BIAS_Z8=False"; F="$B,pair_bias_fuse"
for leg in ${3:-probe ab512 ab256 ab128}; do
  case $leg in
    probe) timeout 600 $PY perf/rfd4/smallsites/probe.py --out $R/probe.json ;;
    ab512) ab $leg 512 1 "$B" $Z8 ;;
    ab256) ab $leg 256 8 "$B" $Z8 ;;
    ab128) ab $leg 128 32 "$B" $Z8 ;;
    fuse512) ab $leg 512 1 "$F" ;;   # the bias fused into the pair transition (Blackhole: WS_PB_PAIR)
    fuse256) ab $leg 256 8 "$F" ;;
    fuse128) ab $leg 128 32 "$F" ;;
    choist512) ab $leg 512 1 "$B,tok_choist" ;;
    carry512) ab $leg 512 1 "$B" "rfd4.trunk.CARRY_LOW=False" ;;
  esac > $R/$leg.log 2>&1
  rc=$?; stamp "$leg rc=$rc"
  [ $rc = 0 ] || case $leg in fuse*|choist*) break ;; esac   # a new kernel that failed once is not retried on a shared chip
done
exec 9>&-; $BOOK rm $OWN
stamp ALLDONE
