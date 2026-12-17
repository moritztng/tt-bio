#!/bin/bash
# bzg-ship-cell chain 1 on Galaxy .33: grade the whole shippable stack against n0 (chips 18-23) while two
# chips (24, 25) time it paired against a concurrent main77 base. Run with setsid; it never waits on a human.
#   R/ship      = the ship tree (origin/main + PR #77 + diff_lanes, triatt_lofi out of BH normal)
#   MG/run{A,B} = n0 full-size folds, MG/run{C,D} = n0 cropped-512 folds, both reused (same seeds, same harness)
set -u
R=/home/ttuser/bzg/bzg-ship-cell; MG=/home/ttuser/bzg/bzg-main-grade
PY=/home/ttuser/bzg/env/bin/python
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
DATA=$MG/spd-data; Q=$R/q1; LEASE=/tmp/tt-bio-device-leases/$(hostname)-card
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
. $R/ship/perf/bzg_precision/pod_lib.sh
# The baseline the pod watch counts new claim lines from. Without it `foreign()` reads the whole claim history as
# new and stops the run on months-old lines (it did at 18:42:41Z, 5 min into launch 1).
CLAIM_N0=$(wc -l < $CLAIM)
A=9TH6_512,9W8A_512,9W3L_512,9LLG_512,9HL2_512,9PCQ_512; B=9W89_512,9TY2_512,9LV4_512,28VJ_512,9DBP_512
S1=9TH6,9W89,9W8A; S2=9TY2,9W3L,9LV4; S3=9LLG,28VJ,9HL2; S4=9DBP,9PCQ
log() { echo "$(date -u +%FT%TZ) $*"; }
mkdir -p $Q/todo $Q/taken $R/out

n=0
for j in "runA 101 $S1" "runA 101 $S2" "runA 101 $S3" "runA 101 $S4" \
         "runB 105 $S1" "runB 105 $S2" "runB 105 $S3" "runB 105 $S4" \
         "runC512 101 $A" "runC512 101 $B" "runD512 105 $A" "runD512 105 $B"; do
  set -- $j; n=$((n+1)); id=b$(printf %02d $n)
  [ -e $Q/taken/$id ] || echo "$1 ship $2 $3 NONE" > $Q/todo/$id
done

# Resume: a job that was taken but never wrote `done` was killed mid-fold, so its output is partial. Drop the
# partial output and put the job back in the queue.
for f in $Q/taken/b*; do
  [ -e "$f" ] || continue; id=$(basename $f)
  ls $R/run*/*/$id-c*/done >/dev/null 2>&1 && continue
  rm -rf $R/run*/*/$id-c*; mv $f $Q/todo/$id
done

free() { flock -n "$LEASE$1.json" true 2>/dev/null || [ ! -e "$LEASE$1.json" ]; }
stopped() { [ -e $R/STOPPED ] && echo yes; }
bench() {   # bench <chip> <run> <tree> <seed> <inputs> <outdir> <levers|NONE>
  local c=$1 out=$6 lv=; mkdir -p $out; [ "$7" = NONE ] || lv="TT_BIO_LEVERS=$7"
  [ -d $R/mcache/c$c ] || { mkdir -p $R/mcache; cp -a $SEED_CACHE $R/mcache/c$c 2>/dev/null || mkdir -p $R/mcache/c$c; }
  for try in 1 2 3; do
    ( cd $R/$3 && env $lv PYTHONPATH=$R/$3 TT_METAL_CACHE=$R/mcache/c$c TT_VISIBLE_DEVICES=$c TT_BIO_LEASE_CARDS=$c \
      TT_BIO_LEASE_HOLDER=worker:bzg-ship-cell timeout 14400 $PY perf/spd/bench.py --model boltz2 --data $DATA \
      --out $out --chip $c --arm $3 --inputs $5 --warm 3 --seed $4 > $out/bench.log.$try 2>&1 ) \
      && { date -u +%FT%TZ > $out/done; return 0; }
    [ -s $out/bench.jsonl ] && mv $out/bench.jsonl $out/bench.jsonl.try$try
    grep -q "active ethernet core" $out/bench.log.$try && flock /tmp/bzg-reset.lock \
      env PATH=/home/ttuser/bzg/env/bin:$PATH timeout 300 tt-smi -r $c >> $out/reset.log 2>&1
    sleep $((60 * try))
  done; return 1
}
worker() {  # worker <chip>: pull grade jobs until the queue is empty
  local c=$1 id
  while :; do
    [ -n "$(stopped)" ] && return 3
    ls $Q/todo/b* >/dev/null 2>&1 || return 0
    free $c || { sleep 60; continue; }
    id=$( cd $Q/todo && for f in b*; do mv $f ../taken/$f 2>/dev/null && { echo $f; break; }; done )
    [ -n "$id" ] || return 0
    set -- $(cat $Q/taken/$id); log "c$c $id start $*"
    bench $c $1 $2 $3 $4 $R/$1/$2/$id-c$c $5; log "c$c $id rc=$? $*"
  done
}

# Timing: one chip ABBA's the ship stack at its own best width (16 folds = two diffusion lanes) against the
# concurrent main77 base at B=8; the other ABBA's the ship stack at B=8, which prices the stack without lanes.
# Both arms reset their chip, hold the shared timing lock and sample AICLK during the timed window.
cell() {   # cell <chip> <arm> <name> <tree-run.sh> <extra args...>
  local c=$1 arm=$2 name=$3 sh=$4 d; shift 4
  d=$R/cell/c$c-$arm; mkdir -p $d
  [ -d $d/metal-cache ] || cp -a $SEED_CACHE $d/metal-cache 2>/dev/null || mkdir -p $d/metal-cache
  BZG_DIR=$d DURATION_S=${DUR:-180} TIMING_LOCK_MODE=sh timeout 2700 bash "$sh" "$name" "$c" "$@" \
    >> $R/out/cell.log 2>&1; log "cell $name c$c rc=$?"
}
timer() {  # timer <chip> <ship-width>
  local c=$1 w=$2 p
  local SHIP=$R/ship/perf/bzg_cell1/run.sh BASE=/home/ttuser/bzg/bzg-census-main77/tt-bio/perf/bzg_cell1/run.sh
  for p in 1 2 3; do
    [ -n "$(stopped)" ] && return 3
    if [ $((p % 2)) = 1 ]; then
      cell $c base base_w8_c${c}_p$p "$BASE" --width 8
      cell $c ship ship_w${w}_c${c}_p$p "$SHIP" --width $w
    else
      cell $c ship ship_w${w}_c${c}_p$p "$SHIP" --width $w
      cell $c base base_w8_c${c}_p$p "$BASE" --width 8
    fi
  done
}

guard() { while sleep 300; do why=$(foreign) && { log "STOP: $why"; echo "$why" > $R/STOPPED
  pkill -INT -f "perf/spd/bench.py.*--out $R/"; pkill -INT -f "cell1.py.*--work-dir $R/cell"
  sleep 30; pkill -KILL -f "perf/spd/bench.py.*--out $R/"; pkill -KILL -f "cell1.py.*--work-dir $R/cell"; return; }; done; }

log "chain1 start tree=$(cat $R/TREE 2>/dev/null)"
guard & G=$!
for c in 18 19 20 21 22 23; do worker $c > $R/out/w_c$c.log 2>&1 & done
timer 24 16 > $R/out/t_c24.log 2>&1 &
timer 25 8  > $R/out/t_c25.log 2>&1 &
wait $(jobs -p | grep -v "^$G$")
kill $G 2>/dev/null
[ -n "$(stopped)" ] && { log "STOPPED, no grade"; exit 3; }
ls $Q/todo/b* >/dev/null 2>&1 && log "WARN jobs left: $(ls $Q/todo)"

cd $R/ship || exit 1
$GPY perf/spd/grade.py $MG/runA/n0 $MG/runB/n0 $R/runA $R/runB --base n0 --test ship --mode normal \
  --data $DATA --out $R/grade_11set_ship.md > $R/grade_11set_ship.log 2>&1; log "grade_11set rc=$?"
$GPY perf/spd/grade.py $MG/runC/n0 $MG/runD/n0 $R/runC512 $R/runD512 --base n0 --test ship --mode normal \
  --data $DATA --out $R/grade_512set_ship.md > $R/grade_512set_ship.log 2>&1; log "grade_512set rc=$?"
grep -h "^### VERDICT\|^SUMMARY" $R/grade_11set_ship.md $R/grade_512set_ship.md
find $R/run* -name 'coords_*.pt' -delete 2>/dev/null
log "CHAIN1 DONE"
