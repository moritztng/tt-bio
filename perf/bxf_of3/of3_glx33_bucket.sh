#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: the bucket DIGEST GATE, then the batch-vs-single parity read.
#
# One chip, two reads, in the order the orchestrator set: nothing is priced until the same
# target folds to the same coordinates bucketed and unbucketed. Accuracy only, no benchlock,
# no clock claim, so a loaded box is fine.
#
# Usage: of3_glx33_bucket.sh <chip> <fast|normal> [target]
set -u
CHIP=$1; MODE=$2; TGT=${3:-28VJ_512}
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
DATA=/home/ttuser/bxf/spd-data
O=$WT/artifacts/bxf-of3/bucket33; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $WT
echo "$(date -u +%FT%TZ) start chip=$CHIP mode=$MODE target=$TGT tree=$(git rev-parse --short HEAD) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $L
g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
[ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
FASTARG=""; [ "$MODE" = fast ] && FASTARG="--fast"

timeout 7200 $PY perf/bxf_of3/bucket_digest.py --tree $WT --data $DATA \
    --target $TGT --bucket 8 $FASTARG --out $O/digest-$MODE.json >> $L 2>&1
rc=$?
echo "$(date -u +%FT%TZ) digest rc=$rc $(tr -d '\n' < $O/digest-$MODE.json 2>/dev/null | head -c 300)" >> $L
touch $O/DONE-digest-$MODE
# The parity read only means anything if the gate passed: a batch cannot be right if one
# target alone is already not.
grep -q '"verdict": "PASS"' $O/digest-$MODE.json 2>/dev/null || {
  echo "$(date -u +%FT%TZ) digest gate did not pass, not running parity" >> $L; exit 5; }

timeout 7200 $PY perf/bxf_of3/batch_parity.py --tree $WT --data $DATA \
    --a 9HL2_512 --b 28VJ_512 $FASTARG --out $O/parity-$MODE.json >> $L 2>&1
rc=$?
echo "$(date -u +%FT%TZ) parity rc=$rc $(tr -d '\n' < $O/parity-$MODE.json 2>/dev/null | head -c 400)" >> $L
touch $O/DONE-$MODE
