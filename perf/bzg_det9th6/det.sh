#!/bin/bash
# bzg-det9th6 on .33: is one Boltz-2 fold of 9TH6 at a fixed seed reproducible?
# One leg = one commit on one chip: two processes, each folding 9TH6 three times at seed 101.
# Six digests: within-process repeats catch an order-dependent op, across-process ones catch leaked state.
#   CHIP=0 SHA=d6aac62da0 TREE=/home/ttuser/bzg/bzg-det9th6/tA bash det.sh
#   CHIP=0 SHA=d6aac62da0 TREE=... RESET=1 PROCS=3 REPS=2 bash det.sh    reset the chip before every process
# RESET=1 is what the bzg-cg-grade det legs did (state/bzg/CGGRADE.md); without it a process inherits the device
# memory the last one left, which hides anything that reads an uninitialised buffer. Only ever our own chips.
set -u
ROW=/home/ttuser/bzg/bzg-det9th6
CHIP=${CHIP:?} SHA=${SHA:?} TREE=${TREE:?} IN=${IN:-9TH6} REPS=${REPS:-3} PROCS=${PROCS:-2} ARM=${ARM:-n0}
PY=/home/ttuser/bzg/env/bin/python DATA=${DATA:-/home/ttuser/bzg/bzg-cg-grade/spd-data}
TAG=${TAG:-$SHA}; RUN=$ROW/run/$TAG-$IN-c$CHIP; S=$ROW/status
mkdir -p $RUN $ROW/mcache
st() { echo "$(date -u +%FT%TZ) [$TAG c$CHIP] $*" >> $S; }
cd $TREE || exit 1
git checkout -q --detach $SHA || { st "checkout $SHA FAILED"; exit 1; }
st "start sha=$(git rev-parse --short=10 HEAD) in=$IN reps=$REPS procs=$PROCS arm=$ARM free=$(df -h --output=avail $ROW | tail -1)"
LIST=$IN; for i in $(seq 2 $REPS); do LIST=$LIST,$IN; done
for p in $(seq 1 $PROCS); do
  if [ "${RESET:-0}" = 1 ]; then
    flock -w 900 /tmp/bzg-reset.lock \
      env PATH=/home/ttuser/bzg/env/bin:$PATH timeout 300 tt-smi -r $CHIP >> $RUN/reset.log 2>&1
    st "  reset chip $CHIP rc=$? (rc 1 from box re-discovery is not a failed reset on .33)"
    sleep 20
  fi
  env PYTHONPATH=$TREE TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
      TT_METAL_CACHE=$ROW/mcache/$SHA-c$CHIP TT_VISIBLE_DEVICES=$CHIP \
      TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bzg-det9th6 ${ENVX:-} \
    timeout 5400 $PY perf/spd/bench.py --model boltz2 --data $DATA --out $RUN/p$p --chip $CHIP \
      --arm "$ARM" --inputs "$LIST" --warm 0 --seed ${SEED:-101} --no-coords >> $RUN/p$p.log 2>&1
  st "  proc $p rc=$? digests: $(grep -o '"digest": "[0-9a-f]*"' $RUN/p$p/bench.jsonl 2>/dev/null | cut -d'"' -f4 | tr '\n' ' ')"
done
U=$(grep -ho '"digest": "[0-9a-f]*"' $RUN/p*/bench.jsonl 2>/dev/null | cut -d'"' -f4 | sort -u | wc -l)
N=$(grep -ho '"digest": "[0-9a-f]*"' $RUN/p*/bench.jsonl 2>/dev/null | wc -l)
st "end unique=$U of $N  -> $([ "$U" = 1 ] && echo REPEATS || echo NONDETERMINISTIC)"
