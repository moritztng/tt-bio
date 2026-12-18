#!/usr/bin/env bash
set -u
BASE=/home/ttuser/bxf/bxf-rfd4
OUT="$BASE/grade33"
LOG="$OUT/logs/gradepair.log"
echo $$ > "$OUT/logs/gradepair.pid"
exec >> "$LOG" 2>&1
export PATH="/home/ttuser/bzg/env/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export TT_BIO_CACHE="/home/ttuser/bzg/cache" PYTHONUNBUFFERED=1
WT="$BASE/wt-bxf"
export PYTHONPATH="$WT:$WT/perf"
cd "$WT" || exit 1
# wait for both generators, each of which owns a pid file; no card is taken here, this leg is CPU.
for f in "$OUT/logs/gen_base_c2.pid" "$OUT/logs/gen_stack_c3.pid"; do
  p=$(cat "$f" 2>/dev/null || echo 0)
  while [ "$p" != 0 ] && kill -0 "$p" 2>/dev/null; do sleep 30; done
done
NB=$(ls $OUT/base/*_generated.cif 2>/dev/null | wc -l); NS=$(ls $OUT/stack/*_generated.cif 2>/dev/null | wc -l)
echo "=== $(date -u +%FT%TZ) base=$NB stack=$NS cifs on disk ==="
# An arm that died mid-run looks finished in ls, so both arms must be full before anything is graded.
if [ "$NB" -lt 32 ] || [ "$NS" -lt 32 ]; then echo "=== SHORT ARM, not grading ==="; exit 3; fi
mkdir -p $OUT/pair $OUT/pool/tt $OUT/pool/ref
s() { ls $OUT/$1/*_s$2_r*_generated.cif 2>/dev/null | tail -1; }
for k in $(seq 0 31); do
  o=$(s stack $k); r=$(s base $k); fl=$(s base $(( (k+1) % 32 )))
  if [ -z "$o" ] || [ -z "$r" ] || [ -z "$fl" ]; then echo "seed $k missing a cif"; continue; fi
  ln -sf "$o" $OUT/pool/tt/; ln -sf "$r" $OUT/pool/ref/
  nice -n 15 python3 perf/rfd4/e2e/grade.py --ours "$o" --upstream "$r" --floor "$fl" --out $OUT/pair/s$k.json >/dev/null 2>&1 \
    || echo "grade s$k failed"
done
nice -n 15 python3 perf/rfd4/quality.py grade --feature binder --tt $OUT/pool/tt --ref $OUT/pool/ref \
  --allow-no-oracle --allow-no-floor --allow-unbound \
  --label "bxf-rfd4: rfn-bh-small 535a83538 V6_LOFI+V6_TOK+fgmask+stats w8 vs main cd2366d73, S336, 32 seeds" \
  --out $OUT/quality-v6fg.json
RC=$?; echo "=== quality rc=$RC ==="
python3 - "$OUT/pair" <<'PY'
import json, sys, glob, statistics
rs=[json.load(open(f)) for f in sorted(glob.glob(sys.argv[1]+"/s*.json"))]
if rs:
    d=[r["rmsd_a"] for r in rs]; fl=[r["seed_floor_a"] for r in rs]
    print(f"STRUCTURE n={len(d)} designed-chain CA RMSD median {statistics.median(d):.2f} A (max {max(d):.2f}) "
          f"against seed floor median {statistics.median(fl):.2f} A, ratio {statistics.median(d)/statistics.median(fl):.3f} (kill line 0.5)")
else:
    print("STRUCTURE no per-seed grades written")
PY
echo "=== $(date -u +%FT%TZ) gradepair done ==="
