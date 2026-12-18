#!/bin/bash
# bzg-variant-fidelity follow-on: grade `+trimul_gin_hifi2+triatt_lofi_sn` (`gh2_tlsn`) on the
# 88-fold cropped-512 set (plus a 12-fold native 11-set shard proving bit-identity with `gh2` at
# S > 512 where `triatt_lofi_sn` is a no-op), then run clean pure-160 W `--warm-switch` 8-pair
# ABBAs on chip 14 so no leg straddles a TDP transition.
set -u
R=/home/ttuser/bzg/bzg-variant-fidelity
MG=/home/ttuser/bzg/bzg-main-grade
T=grade-tree
G=$R/grade_v2
Q=$G/gq_gh2tlsn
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
  log "NOT LAUNCHING: grade_gh2tlsn.sh $(cat $Q/PID) is still alive"; exit 4
fi
echo $$ > $Q/PID
trap 'rm -f $Q/PID' EXIT
rm -f $G/STOPPED_GH2TLSN $Q/ALLDONE

C1=9TH6_512,9W8A_512,9W3L_512; C2=9LLG_512,9HL2_512,9PCQ_512
C3=9W89_512,9TY2_512,9LV4_512; C4=28VJ_512,9DBP_512
S2=9TY2,9W3L,9LV4

LV="+trimul_gin_hifi2+triatt_lofi_sn"
jobs_="runC512 101 $C1|runC512 101 $C2|runC512 101 $C3|runC512 101 $C4|runD512 105 $C1|runD512 105 $C2|runD512 105 $C3|runD512 105 $C4|runA 101 $S2"
n=0
IFS='|' read -ra JJ <<< "$jobs_"
for j in "${JJ[@]}"; do
  n=$((n + 1)); id=f$(printf %02d $n)
  [ -e $Q/taken/$id ] || [ -e $Q/todo/$id ] || echo "$j gh2_tlsn $LV" > $Q/todo/$id
done

for f in $Q/taken/f*; do
  [ -e "$f" ] || continue; id=$(basename $f)
  ls $G/run*/gh2_tlsn/$id-c*/done >/dev/null 2>&1 && continue
  rm -rf $G/run*/gh2_tlsn/$id-c*; mv $f $Q/todo/$id
done

free() { flock -n "$LEASE$1.json" true 2>/dev/null || [ ! -e "$LEASE$1.json" ]; }
stopped() { [ -e $G/STOPPED_GH2TLSN ] && echo yes; }

bench() {
  local c=$1 out=$4 lv="TT_BIO_LEVERS=$6"
  mkdir -p "$out"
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
    ls $Q/todo/f* >/dev/null 2>&1 || return 0
    free $c || { sleep 60; continue; }
    id=$( cd $Q/todo && for f in f*; do mv $f ../taken/$f 2>/dev/null && { echo $f; break; }; done )
    [ -n "$id" ] || return 0
    set -- $(cat $Q/taken/$id); log "c$c $id start $*"
    bench $c "$2" "$3" "$G/$1/$4/$id-c$c" "$4" "$5"; log "c$c $id rc=$? $*"
  done
}

guard() {
  while sleep 60; do
    why=$(foreign) && { log "STOP: $why"; echo "$why" > $G/STOPPED_GH2TLSN
      pkill -INT -f "perf/spd/bench.py.*--out $G/run.*gh2_tlsn"; sleep 30
      pkill -KILL -f "perf/spd/bench.py.*--out $G/run.*gh2_tlsn"; return; }
  done
}

why=$(foreign) && { log "NOT LAUNCHING: $why"; exit 3; }
log "grade_gh2tlsn start jobs=$(ls $Q/todo | wc -l) chips=$CHIPS"
guard & GPID=$!
for c in $CHIPS; do worker $c > $G/out/wf_c$c.log 2>&1 & done
wait $(jobs -p | grep -v "^$GPID$")
touch $Q/ALLDONE; kill $GPID 2>/dev/null
[ -n "$(stopped)" ] && { log "STOPPED, no grade"; exit 3; }

cd $R/$T || exit 1
run_grade() {
  local tag=$1 base=$2 test=$3; shift 3
  $GPY perf/spd/grade.py "$@" --base $base --test $test --mode normal --data $DATA \
    --out $G/reports/grade_${tag}.md > $G/reports/grade_${tag}.log 2>&1
  log "grade_${tag} rc=$? $(grep -m1 '^### VERDICT' $G/reports/grade_${tag}.md 2>/dev/null)"
}

run_grade "512set_gh2_tlsn_vs_base"  base  gh2_tlsn $G/runC512 $G/runD512
run_grade "512set_gh2_tlsn_vs_n0"    n0    gh2_tlsn $MG/runC/n0 $MG/runD/n0 $G/runC512/gh2_tlsn $G/runD512/gh2_tlsn
run_grade "512set_gh2_tlsn_vs_gh2"   gh2   gh2_tlsn $G/runC512 $G/runD512
run_grade "512set_gh2_tlsn_vs_stack" stack gh2_tlsn $G/runC512 $G/runD512
if [ -d /home/ttuser/bzg/bzg-triatt-lx/grade/runA/lofi ]; then
  run_grade "512set_gh2_tlsn_vs_lofi" lofi gh2_tlsn /home/ttuser/bzg/bzg-triatt-lx/grade/runA/lofi \
    /home/ttuser/bzg/bzg-triatt-lx/grade/runB/lofi $G/runC512/gh2_tlsn $G/runD512/gh2_tlsn
fi

# Verify S > 512 bit-identity between gh2_tlsn and gh2 on the 12-fold native 11-set shard (incl. 9TY2 515 aa).
$PY - $G > $G/reports/gh2_tlsn_vs_gh2_11set.txt 2>&1 <<'EOF'
import json, sys, pathlib
G = pathlib.Path(sys.argv[1])
def dig(arm):
    out = {}
    for f in (G / "runA" / arm).glob("*/bench.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if r.get("ev") == "rep" and r.get("digest"):
                out[(r["input"], r["seed"])] = r["digest"]
    return out
a, b = dig("gh2_tlsn"), dig("gh2")
common = sorted(set(a) & set(b))
same = sum(a[k] == b[k] for k in common)
print(f"gh2_tlsn vs gh2 (native 11-set S>512): {same}/{len(common)} folds bit-identical")
for k in common:
    if a[k] != b[k]:
        print("DIFF", k, a[k], b[k])
EOF
log "11set_check: $(head -1 $G/reports/gh2_tlsn_vs_gh2_11set.txt)"

find $G/run*/gh2_tlsn -name 'coords_*.pt' -delete 2>/dev/null || true
log "GRADE_GH2TLSN DONE"

run_abba() {  # run_abba <tag> <b_levers>
  local tag=$1 lv=$2
  why=$(foreign) && { log "ABBA $tag refused: $why"; return 3; }
  log "ABBA $tag start on chip $ABBA_CHIP ($lv)"
  bash $R/$T/perf/bzg_varfid/leg.sh "160w_$tag" $ABBA_CHIP perf/bzg_varfid/ab_b8_fold.py \
    --pairs 8 --warm-switch --a= --b="$lv" \
    --max-load 24 --quiet-wait 1200 --out $R/out/abba_160w_${tag}.json
  local rc=$?
  log "ABBA $tag rc=$rc"
  [ $rc = 0 ] && $PY $R/$T/perf/bzg_varfid/abba_stat.py --max-load 24 $R/out/abba_160w_${tag}.json \
    > $G/reports/abba_160w_${tag}.txt 2>&1
}

if grep -q '^### VERDICT blackhole: PASS' $G/reports/grade_512set_gh2_tlsn_vs_base.md \
   && grep -q '^### VERDICT blackhole: PASS' $G/reports/grade_512set_gh2_tlsn_vs_n0.md; then
  run_abba gh2_tlsn "+trimul_gin_hifi2+triatt_lofi_sn"
fi
run_abba stack "+trimul_gin_hifi2_sn+triatt_lofi_sn"
run_abba gh2   "+trimul_gin_hifi2"
log "ALL DONE"
