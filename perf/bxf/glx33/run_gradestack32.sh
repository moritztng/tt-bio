#!/usr/bin/env bash
# CPU grade of the 32-design timed-configuration pool: per-index structure against the base arm's own
# seed floor, plus the oracle-free binder distribution. Both arms must be full before anything grades.
#
# Fixed 2026-12-18T13:1xZ: the first version looked for all 32 designs in `work/r0/b16/c0`. A packed
# leg writes one directory PER CALL (`c0` holds indices 0-15, `c16` holds 16-31, named by `first_index`),
# so it counted 16, declared SHORT ARM and refused to grade a pool that was complete on disk. Resolve
# every index by glob across the call directories instead of hard-coding one.
set -u
BASE=/home/ttuser/bxf/bxf-rfd4
OUT="$BASE/gradestack"
LOG="$OUT/logs/grade32.log"
echo $$ > "$OUT/logs/grade32.pid"
exec >> "$LOG" 2>&1
export PATH="/home/ttuser/bzg/env/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export TT_BIO_CACHE="/home/ttuser/bzg/cache" PYTHONUNBUFFERED=1
WT="$BASE/wt-bxf"
export PYTHONPATH="$WT:$WT/perf"
cd "$WT" || exit 1

cif() {   # cif <arm> <index> -> path, across every per-call directory of the timed leg
  ls "$OUT/$1"/work/r0/b16/*/pdl1_binder_336_"$2"_generated.cif 2>/dev/null | head -1
}
NB=$(ls $OUT/base/work/r0/b16/*/pdl1_binder_336_*_generated.cif 2>/dev/null | wc -l)
NS=$(ls $OUT/stack/work/r0/b16/*/pdl1_binder_336_*_generated.cif 2>/dev/null | wc -l)
echo "=== $(date -u +%FT%TZ) base=$NB stack=$NS designs on disk (want 32 each) ==="
if [ "$NB" -lt 32 ] || [ "$NS" -lt 32 ]; then echo "=== SHORT ARM, not grading ==="; exit 3; fi

rm -rf $OUT/pair32 $OUT/pool32
mkdir -p $OUT/pair32 $OUT/pool32/tt $OUT/pool32/ref
for k in $(seq 0 31); do
  o=$(cif stack "$k"); r=$(cif base "$k"); fl=$(cif base $(( (k+1) % 32 )))
  [ -n "$o" ] && [ -n "$r" ] && [ -n "$fl" ] || { echo "index $k missing a cif"; continue; }
  ln -sf "$o" $OUT/pool32/tt/s${k}.cif; ln -sf "$r" $OUT/pool32/ref/s${k}.cif
  nice -n 15 python3 perf/rfd4/e2e/grade.py --ours "$o" --upstream "$r" --floor "$fl" \
      --out $OUT/pair32/s$k.json >/dev/null 2>&1 || echo "grade index $k failed"
done
nice -n 15 python3 perf/rfd4/quality.py grade --feature binder --tt $OUT/pool32/tt --ref $OUT/pool32/ref \
  --allow-no-oracle --allow-no-floor --allow-unbound \
  --label "bxf-rfd4 TIMED STACK 32: rfn-bh-small 535a83538 V6_LOFI+V6_TOK+fgmask+stats at sample width 8, b16, vs main b16 auto width, S336, 32 paired designs, .33" \
  --out $OUT/quality-stack32.json
RC=$?; echo "=== quality rc=$RC ==="
python3 - "$OUT/pair32" <<'PY'
import json, sys, glob, statistics
rs = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/s*.json"))]
if rs:
    d = [r["rmsd_a"] for r in rs]; fl = [r["seed_floor_a"] for r in rs]
    print("STRUCTURE n=%d designed-chain CA RMSD median %.2f A (max %.2f) against seed floor median %.2f A, "
          "ratio %.3f (kill line 0.5)" % (len(d), statistics.median(d), max(d), statistics.median(fl),
                                          statistics.median(d) / statistics.median(fl)))
else:
    print("STRUCTURE no per-index grades written")
PY
echo "=== $(date -u +%FT%TZ) grade32 done ==="
