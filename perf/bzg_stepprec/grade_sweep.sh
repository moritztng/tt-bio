#!/bin/bash
# bzg-dit-stepprec grade sweep on Galaxy .33: where may the token DiT switch from the cheap arm to the exact one?
# Arms, all on ONE tree (this branch, `fix-tree`), so the base and every switch point differ by the lever alone:
# Tree: `sweep-tree`, a frozen copy of the branch at launch, so a later fix never mixes trees mid-run.
#   b0      no lever (the ship stack as served)        sp500/sp750/sp875   switch at step 100/150/175 of 200
#   sp1000  every step cheap (the full-schedule ceiling's accuracy)
# Same protocol as bzg-ship-cell chain1: 11-complex full-size set (runA seed 101, runB seed 105) and the cropped-512
# set (runC512 / runD512), cold + 3 warm per complex, 5 samples: 88 paired folds a set an arm. One shared queue,
# one worker a chip; a chip starts only once its gate file exists (the fix test's last leg on that chip).
# b0 also has to reproduce bzg-ship-cell's `ship` folds digest for digest: that is the 88-fold bit-exact check of
# the 1024 fix plus the inert switch code, and the card-independence check, for free.
set -u
R=/home/ttuser/bzg/bzg-dit-stepprec; MG=/home/ttuser/bzg/bzg-main-grade; T=sweep-tree
PY=/home/ttuser/bzg/env/bin/python
GPY=/home/ttuser/bzg/bzg-precision-graded/gradeenv/bin/python
DATA=$MG/spd-data; Q=$R/gq; LEASE=/tmp/tt-bio-device-leases/$(hostname)-card
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
. $R/$T/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
A=9TH6_512,9W8A_512,9W3L_512,9LLG_512,9HL2_512,9PCQ_512; B=9W89_512,9TY2_512,9LV4_512,28VJ_512,9DBP_512
S1=9TH6,9W89,9W8A; S2=9TY2,9W3L,9LV4; S3=9LLG,28VJ,9HL2; S4=9DBP,9PCQ
ARMS="b0:NONE sp750:-diff_lanes+dit_sp750 sp500:-diff_lanes+dit_sp500 sp875:-diff_lanes+dit_sp875 sp1000:-diff_lanes+dit_sp1000"
log() { echo "$(date -u +%FT%TZ) $*"; }
mkdir -p $Q/todo $Q/taken $R/out

# Full-size jobs first (longest), arm-major within a size so the b0 + sp750 pair completes earliest.
n=0
for set in full 512; do
  for arm in $ARMS; do
    name=${arm%%:*}; lv=${arm#*:}
    [ $set = full ] && jobs_="runA 101 $S1|runA 101 $S2|runA 101 $S3|runA 101 $S4|runB 105 $S1|runB 105 $S2|runB 105 $S3|runB 105 $S4" \
                    || jobs_="runC512 101 $A|runC512 101 $B|runD512 105 $A|runD512 105 $B"
    IFS='|' read -ra JJ <<< "$jobs_"
    for j in "${JJ[@]}"; do
      n=$((n+1)); id=g$(printf %02d $n)
      [ -e $Q/taken/$id ] || [ -e $Q/todo/$id ] || echo "$j $name $lv" > $Q/todo/$id
    done
  done
done

# Resume: taken but never `done` = killed mid-fold; drop the partial output, requeue.
for f in $Q/taken/g*; do
  [ -e "$f" ] || continue; id=$(basename $f)
  ls $R/run*/*/$id-c*/done >/dev/null 2>&1 && continue
  rm -rf $R/run*/*/$id-c*; mv $f $Q/todo/$id
done

free() { flock -n "$LEASE$1.json" true 2>/dev/null || [ ! -e "$LEASE$1.json" ]; }
stopped() { [ -e $R/STOPPED-grade_sweep ] && echo yes; }
bench() {   # bench <chip> <seed> <inputs> <outdir> <arm> <levers|NONE>
  local c=$1 out=$4 lv=; mkdir -p $out; [ "$6" = NONE ] || lv="TT_BIO_LEVERS=$6"
  [ -d $R/mcache/c$c ] || { mkdir -p $R/mcache; cp -a $SEED_CACHE $R/mcache/c$c 2>/dev/null || mkdir -p $R/mcache/c$c; }
  for try in 1 2 3; do
    ( cd $R/$T && env $lv PYTHONPATH=$R/$T TT_METAL_CACHE=$R/mcache/c$c TT_VISIBLE_DEVICES=$c TT_BIO_LEASE_CARDS=$c \
      TT_BIO_LEASE_HOLDER=worker:bzg-dit-stepprec timeout 14400 $PY perf/spd/bench.py --model boltz2 --data $DATA \
      --out $out --chip $c --arm $5 --inputs $3 --warm 3 --seed $2 > $out/bench.log.$try 2>&1 ) \
      && { date -u +%FT%TZ > $out/done; return 0; }
    [ -s $out/bench.jsonl ] && mv $out/bench.jsonl $out/bench.jsonl.try$try
    grep -q "active ethernet core" $out/bench.log.$try && flock /tmp/bzg-reset.lock \
      env PATH=/home/ttuser/bzg/env/bin:$PATH timeout 300 tt-smi -r $c >> $out/reset.log 2>&1
    sleep $((60 * try))
  done; return 1
}
worker() {  # worker <chip> [gate file]: pull grade jobs until the queue is empty
  local c=$1 gate=${2:-} id
  while [ -n "$gate" ] && [ ! -e "$gate" ]; do [ -n "$(stopped)" ] && return 3; sleep 60; done
  log "c$c open"
  while :; do
    [ -n "$(stopped)" ] && return 3
    ls $Q/todo/g* >/dev/null 2>&1 || return 0
    free $c || { sleep 60; continue; }
    id=$( cd $Q/todo && for f in g*; do mv $f ../taken/$f 2>/dev/null && { echo $f; break; }; done )
    [ -n "$id" ] || return 0
    set -- $(cat $Q/taken/$id); log "c$c $id start $*"
    bench $c $2 $3 $R/$1/$4/$id-c$c $4 $5; log "c$c $id rc=$? $*"
  done
}
guard() { while sleep 60; do why=$(foreign) && { log "STOP: $why"; echo "$why" > $R/STOPPED-grade_sweep
  pkill -INT -f "perf/spd/bench.py.*--out $R/run"; sleep 30; pkill -KILL -f "perf/spd/bench.py.*--out $R/run"; return; }
  [ -e $R/gq/ALLDONE ] && return; done; }

# The stop sentinel is named after THIS script, and cleared here. It used to be one `$R/STOPPED` shared by every
# script in this row's remote dir: at 21:23Z `fixtest2.sh`, running alongside, saw a transient pod login, touched
# it on its way out and never retracted it, and this sweep read a sibling's finished stop as its own - 15 of 60
# jobs done, 45 dropped, no grade. Every script here polls `foreign` itself every 60 s, so a real intruder still
# stops this run within a minute; nothing is lost by not sharing the file. A stale sentinel must never outlive the
# run that wrote it, hence the `rm -f` (and `$Q/ALLDONE`, which otherwise retires the guard at once on a resume).
# Clearing the sentinel is only safe once the PREVIOUS instance is dead, and at 22:59:25Z it was not. Run 2's
# guard stopped it at 22:56:12Z, but `bench()` retries three times with 60/120/180 s sleeps, so its workers were
# still draining minutes later; this `rm -f` then un-stopped them, run 2 fell through its own `stopped()` check
# and graded the half-finished run at 23:05:25Z (two `INSUFFICIENT: missing complexes` verdicts) while run 3 was
# still folding. Two top-level instances on one queue. So: one instance, enforced by a pid file, and refuse
# rather than clear if the holder is alive.
if [ -e $R/gq/PID ] && kill -0 "$(cat $R/gq/PID 2>/dev/null)" 2>/dev/null && [ "$(cat $R/gq/PID)" != $$ ]; then
  log "NOT LAUNCHING: grade_sweep.sh $(cat $R/gq/PID) is still alive (stop it and let it drain first)"; exit 4
fi
echo $$ > $R/gq/PID
trap 'rm -f $R/gq/PID' EXIT
rm -f $R/STOPPED-grade_sweep $Q/ALLDONE
why=$(foreign) && { log "NOT LAUNCHING: $why"; exit 3; }
log "sweep start tree=$(md5sum $R/$T/tt_bio/tenstorrent.py | cut -c1-8) jobs=$(ls $Q/todo | wc -l)"
guard & G=$!
F=$R/fixtest2
for cg in 15: 20: 22: 27: 1: 2: 23: 18:$F/fix_512b8/status 19:$F/fix_512b5/status 21:$F/fix_768b5/status \
          25:$F/fix_1024b5/status 6:$F/fix_1024b2/status 7:$F/fix_1536b5/status 13:$F/fix_2048b1/status \
          0:$F/fix_256b5/status; do
  worker ${cg%%:*} ${cg#*:} > $R/out/w_c${cg%%:*}.log 2>&1 &
done
wait $(jobs -p | grep -v "^$G$")
touch $Q/ALLDONE; kill $G 2>/dev/null
[ -n "$(stopped)" ] && { log "STOPPED, no grade"; exit 3; }
ls $Q/todo/g* >/dev/null 2>&1 && log "WARN jobs left: $(ls $Q/todo)"

cd $R/$T || exit 1
for arm in sp750 sp500 sp875 sp1000; do
  $GPY perf/spd/grade.py $R/runA $R/runB --base b0 --test $arm --mode normal --data $DATA \
    --out $R/grade_11set_$arm.md > $R/out/grade_11set_$arm.log 2>&1; log "grade_11set $arm rc=$?"
  $GPY perf/spd/grade.py $R/runC512 $R/runD512 --base b0 --test $arm --mode normal --data $DATA \
    --out $R/grade_512set_$arm.md > $R/out/grade_512set_$arm.log 2>&1; log "grade_512set $arm rc=$?"
done
# b0 against bzg-ship-cell's own ship folds: digests must match fold for fold (fix bit-exact, switch code inert).
$PY - $R /home/ttuser/bzg/bzg-ship-cell > $R/b0_vs_ship.txt 2>&1 <<'EOF'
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
a, b = dig(sys.argv[1], "b0"), dig(sys.argv[2], "ship")
common = sorted(set(a) & set(b))
same = sum(a[k] == b[k] for k in common)
print(f"b0 vs ship: {same}/{len(common)} folds bit-identical")
for k in common:
    if a[k] != b[k]:
        print("DIFF", k, a[k], b[k])
EOF
log "b0_vs_ship: $(head -1 $R/b0_vs_ship.txt)"
grep -h "^### VERDICT" $R/grade_*set_sp*.md
find $R/run* -name 'coords_*.pt' -delete 2>/dev/null
log "SWEEP DONE"
