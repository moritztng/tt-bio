#!/bin/bash
# bzg-a2t-fix grade: the fixed tree with dit_sparse_a2t ON vs pre-campaign n0 on the cropped 512-token set,
# 11 inputs x 8 seeds = 88 paired folds, same commands and seeds as bzg-main-grade chain3 (n0 folds reused).
set -u
R=/home/ttuser/bzg/bzg-a2t-fix; G=/home/ttuser/bzg/bzg-main-grade; PY=/home/ttuser/bzg/env/bin/python
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
DATA=$G/spd-data; Q=$R/qg
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
. $G/n0/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)   # only claim lines written after launch count, or 2026-11 history trips foreign()
A=9TH6_512,9W8A_512,9W3L_512,9LLG_512,9HL2_512,9PCQ_512; B=9W89_512,9TY2_512,9LV4_512,28VJ_512,9DBP_512
log() { echo "$(date -u +%FT%TZ) $*"; }
while pgrep -f bzg_a2t_fix/probe.py > /dev/null; do sleep 20; done
ln -sfn $R/tree $R/fix
for r in runC runD; do mkdir -p $R/$r; ln -sfn $G/$r/n0 $R/$r/n0; done
mkdir -p $Q/todo $Q/taken
n=0; for j in "runC 101 $A" "runC 101 $B" "runD 105 $A" "runD 105 $B"; do
  n=$((n+1)); id=g$(printf %02d $n); [ -e $Q/taken/$id ] || echo "$j" > $Q/todo/$id; done
bench() {   # bench <chip> <run> <seed> <inputs> <outdir>
  local c=$1 out=$5; mkdir -p $out
  [ -d $R/mcache/c$c ] || { mkdir -p $R/mcache; cp -a /home/ttuser/bzg/census/metal-cache $R/mcache/c$c 2>/dev/null || mkdir -p $R/mcache/c$c; }
  for try in 1 2; do
    ( cd $R/fix && PYTHONPATH=$R/fix TT_METAL_CACHE=$R/mcache/c$c TT_VISIBLE_DEVICES=$c TT_BIO_LEASE_CARDS=$c \
      TT_BIO_LEASE_HOLDER=worker:bzg-a2t-fix timeout 14400 $PY perf/spd/bench.py --model boltz2 --data $DATA \
      --out $out --chip $c --arm "fix:L=+dit_sparse_a2t" --inputs $4 --seed 101 --warm 3 --seed $3 > $out/bench.log.$try 2>&1 ) \
      && { date -u +%FT%TZ > $out/done; return 0; }
    [ -s $out/bench.jsonl ] && mv $out/bench.jsonl $out/bench.jsonl.try$try
    sleep 60
  done; return 1
}
worker() {
  local c=$1 id
  while :; do
    [ -e $R/STOPPED ] && return 3
    id=$( cd $Q/todo 2>/dev/null && for f in g*; do [ -e "$f" ] && mv $f ../taken/$f 2>/dev/null && { echo $f; break; }; done )
    [ -n "$id" ] || return 0
    set -- $(cat $Q/taken/$id); log "c$c $id start $*"
    bench $c $1 $2 $3 $R/$1/fix/$id-c$c; log "c$c $id rc=$? $*"
  done
}
guard() { while sleep 600; do why=$(foreign) && { log "STOP: $why"; echo "$why" > $R/STOPPED
  pkill -INT -f "perf/spd/bench.py.*--out $R/"; sleep 30; pkill -KILL -f "perf/spd/bench.py.*--out $R/"; return; }; done; }
log "grade chain start"; guard & GP=$!
for c in 0 2; do worker $c > $R/wg_c$c.log 2>&1 & done
wait $(jobs -p | grep -v "^$GP$"); kill $GP 2>/dev/null
[ -e $R/STOPPED ] && { log "STOPPED, no grade"; exit 3; }
cd $G/n0 || exit 1
$GPY perf/spd/grade.py $R/runC/fix $R/runD/fix $G/runC/n0 $G/runD/n0 --base n0 --test fix --mode normal --data $DATA --out $R/grade_512set_fix.md > $R/grade_512set_fix.log 2>&1
log "grade rc=$?"
log "GRADE CHAIN DONE"
