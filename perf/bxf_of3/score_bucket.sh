#!/usr/bin/env bash
# bxf-of3: pull the atom-block-bucket grade off Galaxy .33 and score it on pc.
#
# The bucket is NOT bit-exact (proved: the pad leaks nothing, the no-op case is exact to every
# digit, so what moves is tile-boundary arithmetic). A digest gate therefore cannot decide it;
# the charter's accuracy grade can, and grade.py already carries that charter's bars. So the
# judgement here is grade.py's own verdict, not a threshold picked after seeing the numbers.
#
# On PASS in both modes this creates artifacts/bxf-of3/bgrade33/BUCKET-GRADED-OK on .33, which
# is the sentinel the two .33 rate lanes wait on. On anything else it writes the verdict and
# stops: nothing gets priced on an engine that cannot ship.
set -u
G=/home/moritz/.coworker/scripts/glx33.sh
R=/home/moritz/bxf-of3-grade
PY=/home/moritz/pfm-accuracy-data/venv/bin/python
SET=${1:-s512}
L=$R/score-$SET.log
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }

say "waiting for DONE-$SET-fast and DONE-$SET-normal on .33"
for _ in $(seq 1 720); do
  n=$($G "ls /home/ttuser/bxf/bxf-of3/artifacts/bxf-of3/bgrade33/DONE-$SET-fast /home/ttuser/bxf/bxf-of3/artifacts/bxf-of3/bgrade33/DONE-$SET-normal 2>/dev/null | wc -l")
  [ "${n:-0}" = 2 ] && break
  sleep 60
done
[ "${n:-0}" = 2 ] || { say "both arms still unfinished after 12 h, giving up"; exit 5; }
say "both lanes done, pulling"

mkdir -p $R/bgrade33
$G "cd /home/ttuser/bxf/bxf-of3/artifacts/bxf-of3/bgrade33 && tar cz --exclude='coords_*.pt' ." > $R/bgrade33.tgz 2>>$L
tar xzf $R/bgrade33.tgz -C $R/bgrade33 || { say "untar failed"; exit 6; }
say "pulled $(du -sh $R/bgrade33 | cut -f1)"

# bench.jsonl records carry absolute struct_dir paths from .33; point them at the local copy.
find $R/bgrade33 -name bench.jsonl -print0 | xargs -0 -r sed -i \
  "s#/home/ttuser/bxf/bxf-of3/artifacts/bxf-of3/bgrade33#$R/bgrade33#g"

ok=1
for mode in fast normal; do
  [ $mode = fast ] && p=f || p=n
  say "grading $mode: ${p}base vs ${p}test"
  $PY $R/perf/spd/grade.py $R/bgrade33/$SET-${p}base $R/bgrade33/$SET-${p}test \
      --base ${p}base --test ${p}test --mode $mode --data /home/moritz/spd-data \
      --out $R/grade-$SET-$mode.md > $R/grade-$SET-$mode.log 2>&1
  rc=$?
  v=$(grep -hoE '^SUMMARY: .*|^### VERDICT .*' $R/grade-$SET-$mode.md $R/grade-$SET-$mode.log 2>/dev/null | head -2 | tr '\n' ' ')
  say "$mode rc=$rc verdict=${v:-<none>}"
  # PASS only, and only when nothing else is in the verdict line: FAIL and INSUFFICIENT both stop.
  echo "$v" | grep -qE 'PASS' && ! echo "$v" | grep -qE 'FAIL|INSUFFICIENT|INVALID' || ok=0
done

if [ $ok = 1 ]; then
  say "both modes PASS -- creating the sentinel"
  $G "printf '%s\n' 'graded on pc $(date -u +%FT%TZ), set=$SET, grade.py verdict PASS in fast and normal' > /home/ttuser/bxf/bxf-of3/artifacts/bxf-of3/bgrade33/BUCKET-GRADED-OK"
  say "sentinel created"
else
  say "NOT creating the sentinel: at least one mode did not PASS. Read grade-$SET-*.md."
fi
