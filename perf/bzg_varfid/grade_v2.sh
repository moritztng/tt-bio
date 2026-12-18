#!/bin/bash
# bzg-variant-fidelity: full 88-fold native 11-set + 88-fold cropped-512 release grade on .33,
# followed by a clean --warm-switch 12-pair ABBA of the stack once the host quiets down.
#
# Arms (all on ONE frozen copy of this branch, `$R/grade-tree`, so only the lever spec varies):
#   base   NONE                                   main as shipped (3dac3bb187); verified bit-exact vs ship
#   stack  +trimul_gin_hifi2_sn+triatt_lofi_sn    the variant-scoped stack (-0.054 s/fold @ 160 W)
#   tlsn   +triatt_lofi_sn                        solo fallback (-0.033 s/fold @ 160 W)
#   gh2    +trimul_gin_hifi2                      the rejected unscoped arm (KLJOULES arm-vs-arm rule)
#
# Queue order: `base` + `stack` first (full 11-set, then 512-set), then `tlsn`, then `gh2`, so the
# primary verdict lands earliest even if something interrupts late.
set -u
R=/home/ttuser/bzg/bzg-variant-fidelity
MG=/home/ttuser/bzg/bzg-main-grade
T=grade-tree
G=$R/grade_v2
Q=$G/gq
PY=/home/ttuser/bzg/env/bin/python
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
DATA=$R/spd-data
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
LEASE=/tmp/tt-bio-device-leases/$(hostname)-card
CHIPS=${CHIPS:-"3 4 10 11 14 16 17 28 30"}
ABBA_CHIP=${ABBA_CHIP:-14}
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

. $R/$T/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }

mkdir -p $Q/todo $Q/taken $G/out $G/reports
if [ -e $Q/PID ] && kill -0 "$(cat $Q/PID 2>/dev/null)" 2>/dev/null && [ "$(cat $Q/PID)" != $$ ]; then
  log "NOT LAUNCHING: grade_v2.sh $(cat $Q/PID) is still alive"; exit 4
fi
echo $$ > $Q/PID
trap 'rm -f $Q/PID' EXIT
rm -f $G/STOPPED $Q/ALLDONE

S1=9TH6,9W89,9W8A; S2=9TY2,9W3L,9LV4; S3=9LLG,28VJ,9HL2; S4=9DBP,9PCQ
C1=9TH6_512,9W8A_512,9W3L_512; C2=9LLG_512,9HL2_512,9PCQ_512
C3=9W89_512,9TY2_512,9LV4_512; C4=28VJ_512,9DBP_512

ARMS="base:NONE stack:+trimul_gin_hifi2_sn+triatt_lofi_sn tlsn:+triatt_lofi_sn gh2:+trimul_gin_hifi2"

n=0
enqueue_arm() {
  local name=$1 lv=$2 set=$3 jobs_
  if [ "$set" = full ]; then
    jobs_="runA 101 $S1|runA 101 $S2|runA 101 $S3|runA 101 $S4|runB 105 $S1|runB 105 $S2|runB 105 $S3|runB 105 $S4"
  else
    jobs_="runC512 101 $C1|runC512 101 $C2|runC512 101 $C3|runC512 101 $C4|runD512 105 $C1|runD512 105 $C2|runD512 105 $C3|runD512 105 $C4"
  fi
  IFS='|' read -ra JJ <<< "$jobs_"
  for j in "${JJ[@]}"; do
    n=$((n + 1)); id=g$(printf %02d $n)
    [ -e $Q/taken/$id ] || [ -e $Q/todo/$id ] || echo "$j $name $lv" > $Q/todo/$id
  done
}

# Primary pair (base + stack) first across both sets, then tlsn fallback, then gh2 arm-vs-arm.
for set in full 512; do
  enqueue_arm base NONE $set
  enqueue_arm stack +trimul_gin_hifi2_sn+triatt_lofi_sn $set
done
for set in full 512; do
  enqueue_arm tlsn +triatt_lofi_sn $set
done
for set in full 512; do
  enqueue_arm gh2 +trimul_gin_hifi2 $set
done

# Resume any taken job whose `done` marker was never written.
for f in $Q/taken/g*; do
  [ -e "$f" ] || continue; id=$(basename $f)
  ls $G/run*/*/$id-c*/done >/dev/null 2>&1 && continue
  rm -rf $G/run*/*/$id-c*; mv $f $Q/todo/$id
done

free() { flock -n "$LEASE$1.json" true 2>/dev/null || [ ! -e "$LEASE$1.json" ]; }
stopped() { [ -e $G/STOPPED ] && echo yes; }

bench() {  # bench <chip> <seed> <inputs> <outdir> <arm> <levers|NONE>
  local c=$1 out=$4 lv=
  mkdir -p "$out"
  [ "$6" = NONE ] || lv="TT_BIO_LEVERS=$6"
  [ -d $R/mcache/c$c ] || { mkdir -p $R/mcache; cp -a $SEED_CACHE $R/mcache/c$c 2>/dev/null || mkdir -p $R/mcache/c$c; }
  for try in 1 2 3; do
    ( cd $R/$T && env $lv PYTHONPATH=$R/$T TT_METAL_CACHE=$R/mcache/c$c TT_VISIBLE_DEVICES=$c \
      TT_BIO_LEASE_CARDS=$c TT_BIO_LEASE_HOLDER=worker:bzg-variant-fidelity timeout 14400 \
      $PY perf/spd/bench.py --model boltz2 --data $DATA --out "$out" --chip $c --arm $5 \
      --inputs $3 --warm 3 --seed $2 > "$out/bench.log.$try" 2>&1 ) \
      && { date -u +%FT%TZ > "$out/done"; return 0; }
    [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
    grep -q "active ethernet core" "$out/bench.log.$try" && flock /tmp/bzg-reset.lock \
      env PATH=/home/ttuser/bzg/env/bin:$PATH timeout 300 tt-smi -r $c >> "$out/reset.log" 2>&1
    sleep $((60 * try))
  done
  return 1
}

worker() {
  local c=$1 id
  log "c$c open"
  while :; do
    [ -n "$(stopped)" ] && return 3
    ls $Q/todo/g* >/dev/null 2>&1 || return 0
    free $c || { sleep 60; continue; }
    id=$( cd $Q/todo && for f in g*; do mv $f ../taken/$f 2>/dev/null && { echo $f; break; }; done )
    [ -n "$id" ] || return 0
    set -- $(cat $Q/taken/$id); log "c$c $id start $*"
    bench $c "$2" "$3" "$G/$1/$4/$id-c$c" "$4" "$5"; log "c$c $id rc=$? $*"
  done
}

guard() {
  while sleep 60; do
    why=$(foreign) && { log "STOP: $why"; echo "$why" > $G/STOPPED
      pkill -INT -f "perf/spd/bench.py.*--out $G/run"; sleep 30
      pkill -KILL -f "perf/spd/bench.py.*--out $G/run"; return; }
  done
}

why=$(foreign) && { log "NOT LAUNCHING: $why"; exit 3; }
log "grade_v2 start tree=$(md5sum $R/$T/tt_bio/tenstorrent.py | cut -c1-8) jobs=$(ls $Q/todo | wc -l) chips=$CHIPS"
guard & GPID=$!
for c in $CHIPS; do worker $c > $G/out/w_c$c.log 2>&1 & done
wait $(jobs -p | grep -v "^$GPID$")
touch $Q/ALLDONE; kill $GPID 2>/dev/null
[ -n "$(stopped)" ] && { log "STOPPED, no grade"; exit 3; }
ls $Q/todo/g* >/dev/null 2>&1 && log "WARN jobs left: $(ls $Q/todo)"

# Refresh grade_cache from bzg-main-grade if newer, without touching bzg-main-grade.
[ -f $MG/spd-data/grade_cache.json ] && cp -u $MG/spd-data/grade_cache.json $DATA/grade_cache.json 2>/dev/null || true

cd $R/$T || exit 1
run_grade() {  # run_grade <tag> <base> <test> <dirs...>
  local tag=$1 base=$2 test=$3; shift 3
  $GPY perf/spd/grade.py "$@" --base $base --test $test --mode normal --data $DATA \
    --out $G/reports/grade_${tag}.md > $G/reports/grade_${tag}.log 2>&1
  log "grade_${tag} rc=$? $(grep -m1 '^### VERDICT' $G/reports/grade_${tag}.md 2>/dev/null)"
}

# 11-set (native) grades
for arm in stack tlsn gh2; do
  run_grade "11set_${arm}_vs_base" base $arm $G/runA $G/runB
  run_grade "11set_${arm}_vs_n0"   n0   $arm $MG/runA/n0 $MG/runB/n0 $G/runA/$arm $G/runB/$arm
done
run_grade "11set_base_vs_n0"   n0  base  $MG/runA/n0 $MG/runB/n0 $G/runA/base $G/runB/base
run_grade "11set_stack_vs_gh2" gh2 stack $G/runA $G/runB

# Cropped-512 grades
for arm in stack tlsn gh2; do
  run_grade "512set_${arm}_vs_base" base $arm $G/runC512 $G/runD512
  run_grade "512set_${arm}_vs_n0"   n0   $arm $MG/runC/n0 $MG/runD/n0 $G/runC512/$arm $G/runD512/$arm
done
run_grade "512set_base_vs_n0"   n0   base  $MG/runC/n0 $MG/runD/n0 $G/runC512/base $G/runD512/base
run_grade "512set_stack_vs_gh2" gh2  stack $G/runC512 $G/runD512
if [ -d /home/ttuser/bzg/bzg-triatt-lx/grade/runA/lofi ]; then
  run_grade "512set_tlsn_vs_lofi" lofi tlsn /home/ttuser/bzg/bzg-triatt-lx/grade/runA/lofi \
    /home/ttuser/bzg/bzg-triatt-lx/grade/runB/lofi $G/runC512/tlsn $G/runD512/tlsn
fi

# Verify base digests match bzg-ship-cell's `ship` folds fold-for-fold.
$PY - $G /home/ttuser/bzg/bzg-ship-cell > $G/reports/base_vs_ship.txt 2>&1 <<'EOF'
import json, sys, pathlib
def dig(root, arm):
    out = {}
    for f in pathlib.Path(root).glob(f"run*/{arm}/*/bench.jsonl"):
        run = f.parts[-4]
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if r.get("ev") == "rep" and r.get("digest"):
                out[(run, r["input"], r["seed"])] = r["digest"]
    return out
a, b = dig(sys.argv[1], "base"), dig(sys.argv[2], "ship")
common = sorted(set(a) & set(b))
same = sum(a[k] == b[k] for k in common)
print(f"base vs ship: {same}/{len(common)} folds bit-identical")
for k in common:
    if a[k] != b[k]:
        print("DIFF", k, a[k], b[k])
EOF
log "base_vs_ship: $(head -1 $G/reports/base_vs_ship.txt)"

# Reclaim coords_*.pt now that every grade report is written (CIFs stay intact).
find $G/run* -name 'coords_*.pt' -delete 2>/dev/null || true
log "GRADE_V2 DONE"

# Now that all 9 chips are idle and load is dropping, run a clean --warm-switch 12-pair ABBA
# of the stack on chip $ABBA_CHIP (160 W, AICLK sampled during folds).
why=$(foreign) && { log "ABBA refused: $why"; exit 3; }
log "final_stack ABBA start on chip $ABBA_CHIP"
bash $R/$T/perf/bzg_varfid/leg.sh final_stack $ABBA_CHIP perf/bzg_varfid/ab_b8_fold.py \
  --pairs 12 --warm-switch --a= --b=+trimul_gin_hifi2_sn+triatt_lofi_sn \
  --max-load 12 --quiet-wait 1200 --out $R/out/abba_final_stack.json
rc=$?
log "final_stack ABBA rc=$rc"
[ $rc = 0 ] && $PY $R/$T/perf/bzg_varfid/abba_stat.py $R/out/abba_final_stack.json > $G/reports/abba_final_stack.txt 2>&1
log "ALL DONE"
