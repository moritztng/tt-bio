#!/bin/bash
# rfn-wh-rest on one booked Blackhole chip: the fused pair recycle against today's three programs on both pair
# streams, and the outer_residual head's word-copy stages (not in the default legs: a measured no on Wormhole). Standalone programs launched from the host, so a loaded box moves them:
# every leg stamps the load, and each JSON carries AICLK. A finished leg (non-empty output) is skipped.
#   rec<N>  perf/rfd4/e2e/recycle_fused.py at N: composed (rms_norm + projection + rne_add) and fused, interleaved,
#           graded against float64. rec<N>z8: the bfloat8_b stream (--z8), which an unpadded Blackhole design runs
#   or<N>   perf/spd_trimul/or_head.py at N: real, no pj row copy (DM 8), and the stats producer under DM 8 / 16 / 24
#   bash perf/rfd4/e2e/rest_bh.sh <chip> <outdir> [legs]      (run from a snapshot tree with .sha)
set -u
N=$1; R=$2; WT=$(cd "$(dirname "$0")/../../.." && pwd)
PY=$HOME/tt-bio-dev/env/bin/python; BOOK="python3 $HOME/spd/feed/book.py"; OWN=rfn-wh-rest
mkdir -p $R; R=$(cd $R && pwd); cd $WT
export TT_VISIBLE_DEVICES=$N TT_BIO_LEASE_CARDS=$N TT_BIO_LEASE_HOLDER=worker:$OWN PYTHONPATH=$WT:$WT/perf
stamp() { echo "$1 $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)" >> $R/done; }
NOTE="rfn-wh-rest RFD4 fused pair recycle, bf16 and bfp8 streams, 512 and 352, module timing, one chip"
stamp "booked $($BOOK add $OWN $N ${HOLD_S:-900} --note "$NOTE")"
DEADLINE=$(( $(date +%s) + ${WAIT_S:-43200} ))
until [ "$($BOOK active $N 2>/dev/null)" = $OWN ]; do
  [ $(date +%s) -gt $DEADLINE ] && { stamp "no window by the deadline"; exit 4; }
  $BOOK add $OWN $N ${HOLD_S:-900} --note "$NOTE" > /dev/null; sleep 60
done
exec 9>"$HOME/spd_qb2_chip$N.lock"; flock -w 600 9 || { stamp "flock timeout"; exit 3; }
while fuser "/dev/tenstorrent/$N" > /dev/null 2>&1; do sleep 20; done
stamp "start chip $N tree $(cat .sha 2>/dev/null)"
for leg in ${3:-rec512z8 rec512 rec352z8 rec352}; do
  n=${leg#rec}; n=${n#or}; z8=; case $n in *z8) n=${n%z8}; z8=--z8 ;; esac
  case $leg in
    rec*) [ -s $R/$leg.jsonl ] || timeout 240 $PY perf/rfd4/e2e/recycle_fused.py --n $n --c 384 --rounds 5 --reps 10 $z8 \
            --out $R/$leg.jsonl > $R/$leg.log 2>&1 ;;
    or*) [ -s $R/$leg.jsonl ] || timeout 200 $PY perf/spd_trimul/or_head.py --ns $n --c 384 --reps 30 --dm 0,8 --stats \
            --sdm 8,16,24 --out $R/$leg.jsonl > $R/$leg.log 2>&1 ;;
  esac
  stamp "$leg rc=$?"
done
stamp "end"
