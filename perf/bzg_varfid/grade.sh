#!/bin/bash
# bzg-variant-fidelity: 88-fold cropped-512 normal grade of the variant-scoped arms, on the row's booked chips.
#
# Arms, ONE tree (so nothing but the lever set differs between them). ARMS picks which are folded:
#   base   main as shipped (0779f25e2a), no new lever -- this tree's own position against the reference
#   gh2sn  +trimul_gin_hifi2_sn   (TriMul in-projection HiFi2 on the starting-node variant only)
#   gh2    +trimul_gin_hifi2      (the unscoped arm KLJOULES.md rejected, for the arm-vs-arm grade)
#   tlsn   +triatt_lofi_sn        (already graded by bzg-triatt-lx on its own tree)
#   stack  +trimul_gin_hifi2_sn+triatt_lofi_sn   (perturbations are sub-additive: approve as a stack or not)
# Each arm folds the same 11 cropped-512 complexes x seeds 101-108 = 88 folds, and is graded
#   <arm> vs n0    the pre-registered gate; n0 is the campaign reference (PR #53), folds reused from
#                  bzg-main-grade run{C,D}/n0, which is what every other BZG row grades against
#   <arm> vs base  the lever's own effect on THIS tree, paired on the same complexes and seeds, so the
#                  five merges between #53 and #79 cannot be read as the lever's doing
#   stack vs gh2   KLJOULES.md rule: grade a fidelity arm against the arm it is meant to rescue
set -u
R=/home/ttuser/bzg/bzg-variant-fidelity
T=$R/tt-bio
PY=/home/ttuser/bzg/env/bin/python
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
DATA=$R/spd-data
N0=/home/ttuser/bzg/bzg-main-grade
Q=$R/gq-$(echo $ARMS | tr -d " ")   # arm-scoped: job ids are positional, so two runs must not share a queue
LEASE=/tmp/tt-bio-device-leases/$(hostname)-card
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CHIPS=${CHIPS:-"14 16 17 28 30"}
# Arms to fold this run. Each is a lever spec in levers_of; n0 always comes from bzg-main-grade.
ARMS=${ARMS:-"base stack"}
# Within-tree gradings to run after the folds, as base:test pairs.
PAIRS=${PAIRS:-"base:stack"}
# Four input shards so 16 jobs spread evenly over six chips.
SHARDS="9TH6_512,9W8A_512,9W3L_512 9LLG_512,9HL2_512,9PCQ_512 9W89_512,9TY2_512,9LV4_512 28VJ_512,9DBP_512"
. $T/perf/bzg_precision/pod_lib.sh
# foreign() only reads CLAIM lines past CLAIM_N0; unset, it rereads the whole history and every long-released
# claim refuses the run (it did at 19:04Z, leaving the chips idle).
CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }

mkdir -p $Q/todo $Q/taken $R/grade
n=0
for arm in $ARMS; do
  for j in "runA 101" "runB 105"; do
    for sh in $SHARDS; do
      set -- $j
      n=$((n + 1)); id=g$(printf %02d $n)
      [ -e $Q/taken/$id ] || echo "$1 $arm $2 $sh" > $Q/todo/$id
    done
  done
done

levers_of() {
  case $1 in
    gh2sn) echo "+trimul_gin_hifi2_sn" ;;
    gh2)   echo "+trimul_gin_hifi2" ;;
    tlsn)  echo "+triatt_lofi_sn" ;;
    stack) echo "+trimul_gin_hifi2_sn+triatt_lofi_sn" ;;
    *)     echo NONE ;;                          # base: main as shipped
  esac
}
free() { flock -n "$LEASE$1.json" true 2>/dev/null || [ ! -e "$LEASE$1.json" ]; }
stopped() { [ -e $R/grade/STOPPED ] && echo yes; }

bench() {   # bench <chip> <run> <arm> <seed> <inputs>
  local c=$1 run=$2 arm=$3 seed=$4 inputs=$5 out lv
  out=$R/grade/$run/$arm/$(basename $6)-c$c
  lv=$(levers_of $arm); [ "$lv" = NONE ] && lv= || lv="TT_BIO_LEVERS=$lv"
  mkdir -p "$out" $R/mcache/c$c
  for try in 1 2 3; do
    ( cd $T && env $lv PYTHONPATH=$T TT_METAL_CACHE=$R/mcache/c$c TT_VISIBLE_DEVICES=$c \
      TT_BIO_LEASE_CARDS=$c TT_BIO_LEASE_HOLDER=worker:bzg-variant-fidelity timeout 14400 \
      $PY perf/spd/bench.py --model boltz2 --data $DATA --out "$out" --chip $c --arm $arm \
      --inputs $inputs --warm 3 --seed $seed > "$out/bench.log.$try" 2>&1 ) \
      && { date -u +%FT%TZ > "$out/done"; return 0; }
    [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
    grep -q "active ethernet core" "$out/bench.log.$try" && flock /tmp/bzg-reset.lock \
      env PATH=/home/ttuser/bzg/env/bin:$PATH timeout 300 tt-smi -r $c >> "$out/reset.log" 2>&1
    sleep $((60 * try))
  done
  return 1
}

worker() {  # worker <chip>
  local c=$1 id
  while :; do
    [ -n "$(stopped)" ] && return 3
    ls $Q/todo/g* >/dev/null 2>&1 || return 0
    free $c || { sleep 60; continue; }
    id=$( cd $Q/todo && for f in g*; do mv $f ../taken/$f 2>/dev/null && { echo $f; break; }; done )
    [ -n "$id" ] || return 0
    set -- $(cat $Q/taken/$id); log "c$c $id start $*"
    bench $c "$1" "$2" "$3" "$4" "$id"; log "c$c $id rc=$? $*"
  done
}

guard() {
  while sleep 600; do
    why=$(foreign) && { log "STOP: $why"; echo "$why" > $R/grade/STOPPED
      pkill -INT -f "perf/spd/bench.py.*--out $R/grade"; sleep 30
      pkill -KILL -f "perf/spd/bench.py.*--out $R/grade"; return; }
  done
}

log "grade start, arms $ARMS, chips $CHIPS"
# The three timing ABBAs own these chips first. Their legs run behind /tmp/bzg-timing.lock and a grade fold
# does not take that lock, so wait for all three drivers to finish (status file ends with an rc= line) before
# putting any fold on a chip. 90 min cap, after which the ABBAs are stuck and the grade should not wait on them.
t0=$(date +%s)
while :; do
  left=0
  for f in gh2sn tlsn gh2sn_vs_gh2; do [ -e $R/out/$f.status ] && { grep -q "^rc=" $R/out/$f.status || left=$((left + 1)); }; done
  [ $left = 0 ] && break
  [ $(( $(date +%s) - t0 )) -gt 5400 ] && { log "ABBA still running after 90 min, starting anyway"; break; }
  sleep 60
done
log "ceiling ABBAs done, waited $(( $(date +%s) - t0 ))s"
why=$(foreign) && { log "refused: $why"; exit 3; }
guard & G=$!
for c in $CHIPS; do worker $c > $R/out/gw_c$c.log 2>&1 & done
wait $(jobs -p | grep -v "^$G$")
[ -n "$(stopped)" ] && { kill $G 2>/dev/null; log "STOPPED, no grade"; exit 3; }
ls $Q/todo/g* >/dev/null 2>&1 && log "WARN jobs left: $(ls $Q/todo)"
kill $G 2>/dev/null

cd $T || exit 1
for arm in $ARMS; do
  $GPY perf/spd/grade.py $N0/runC/n0 $N0/runD/n0 $R/grade/runA/$arm $R/grade/runB/$arm \
    --base n0 --test $arm --mode normal --data $DATA --out $R/grade/grade_512_${arm}_vs_n0.md \
    > $R/grade/grade_512_${arm}_vs_n0.log 2>&1
  log "grade_512_${arm}_vs_n0 rc=$?"
done
# Within-tree pairings: every arm against `base`, and the stack against the rejected unscoped arm.
for pair in $PAIRS; do
  b=${pair%%:*}; t=${pair##*:}
  [ -d $R/grade/runA/$b ] && [ -d $R/grade/runA/$t ] || { log "skip $t vs $b (not folded)"; continue; }
  $GPY perf/spd/grade.py $R/grade/runA $R/grade/runB --base $b --test $t --mode normal --data $DATA \
    --out $R/grade/grade_512_${t}_vs_${b}.md > $R/grade/grade_512_${t}_vs_${b}.log 2>&1
  log "grade_512_${t}_vs_${b} rc=$?"
done
log "GRADE DONE"
