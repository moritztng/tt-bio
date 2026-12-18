#!/bin/bash
# bxf-esmf: chained behind the IL=16 chain probe on qb1 card 3. Fast-forwards the worktree to the
# pushed branch HEAD (so the base arm g0 is the shipping BH fast set), reads the probe's own JSON, and
# runs the accuracy grade for +trimul_t1b8+trimul_t1b8_il16 ONLY if it paid on the page cell. A lever
# that does not pay does not earn 2 h of card time.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/grade_il16
LOG=$OUT/run.log
WAIT_PID=$1
cd "$WT" || exit 1
mkdir -p "$OUT"
echo "=== il16 grade chain start $(date -u +%FT%TZ) pid=$$ waiting on $WAIT_PID ===" >> "$LOG"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
echo "=== probe gone $(date -u +%FT%TZ) ===" >> "$LOG"
git fetch -q origin wk/bxf-esmf >> "$LOG" 2>&1
git merge --ff-only -q FETCH_HEAD >> "$LOG" 2>&1 || { echo "=== MERGE FAILED, stopping ===" >> "$LOG"; exit 1; }
echo "=== at $(git rev-parse --short HEAD) ===" >> "$LOG"

DEC=$("$PY" - "$WT/artifacts/bxf-esmf/probe_t1b8_chain.json" <<'PY'
import json, sys
try:
    r = {d["name"]: d for d in json.load(open(sys.argv[1]))}
except Exception as e:
    print("NO json: %s" % e); raise SystemExit
need = ("base0", "base1", "stack", "stack_il16")
if not all(k in r for k in need):
    print("NO missing arms: have %s" % sorted(r)); raise SystemExit
drift = abs(r["base0"]["wall_s"] - r["base1"]["wall_s"])
d = r["stack"]["wall_s"] - r["stack_il16"]["wall_s"]
clk = min(x.get("aiclk_median") or 0 for x in r.values())
ok = d >= 0.08 and clk >= 1200
print("%s stack=%.3f stack_il16=%.3f delta=%+.3f drift=%.3f clk_min_median=%s"
      % ("YES" if ok else "NO", r["stack"]["wall_s"], r["stack_il16"]["wall_s"], d, drift, clk))
PY
)
echo "=== decision: $DEC ===" >> "$LOG"
case "$DEC" in YES*) ;; *) echo "=== not grading $(date -u +%FT%TZ) ===" >> "$LOG"; exit 0;; esac

export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$WT"
I512=$(awk 'NR>1{printf "%s,", $1}' perf/pfm_accuracy/set512.tsv | sed 's/,$//')
IFULL=$(awk 'NR>1{printf "%s,", $1}' perf/pfm_accuracy/set.tsv | sed 's/,$//')
LEV="trimul_t1b8+trimul_t1b8_il16"
for leg in "s512:g0::$I512" "s512:g1:+$LEV:$I512" "full:g0::$IFULL" "full:g1:+$LEV:$IFULL"; do
  set_name=${leg%%:*}; rest=${leg#*:}
  arm=${rest%%:*}; rest=${rest#*:}
  lev=${rest%%:*}; inputs=${rest#*:}
  dir="$OUT/$set_name-$arm"
  if [ -s "$dir/bench.jsonl" ] && [ "$(grep -c warm "$dir/bench.jsonl")" -ge 44 ]; then
    echo "=== SKIP complete $set_name-$arm ===" >> "$LOG"; continue
  fi
  spec="$arm:fast"; [ -n "$lev" ] && spec="$arm:L=$lev:fast"
  echo "=== LEG $(date -u +%FT%TZ) $set_name $arm spec=$spec ===" >> "$LOG"
  timeout 9000 "$PY" perf/spd/bench.py --out "$dir" --chip 3 --model esmfold2-fast \
    --arm "$spec" --inputs "$inputs" --warm 4 --seed 101 --samples 5 >> "$LOG" 2>&1
  echo "=== LEG rc=$? $(date -u +%FT%TZ) $set_name $arm ===" >> "$LOG"
done
echo "=== il16 grade ALL DONE $(date -u +%FT%TZ) ===" >> "$LOG"
