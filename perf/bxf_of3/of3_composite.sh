#!/usr/bin/env bash
# bxf-of3 COMPOSITE cell (orchestrator directive 2026-12-19T02:4xZ): what has BXF bought OpenFold3
# end to end, in one served cell with one protocol?
#
#   Arm A = the pre-BXF tree (main 287dc05c5, the SPD gapboard baseline), width 1, stock defaults.
#   Arm B = today's main (e7e289f5f), width 6, stock defaults.
#
# Same six served targets, same chip, same process shape, A/B/B/A, two passes a leg and only pass 2
# (fully warm) is read. Both arms are read over the SAME six folds: rate.py's own rate_s drops job 1
# at width 1 but keeps all six at width 6, so the scorer sums pass-2 folds instead.
# Nothing from wk/bxf-of3 is armed: this measures what a user gets, not what is proposed.
set -u
exec 9>/tmp/bxf-of3-composite.lock
flock -n 9 || { echo "another copy holds the composite lane"; exit 0; }
WT=/home/ttuser/.coworker/wt/bxf-of3
PY=/home/ttuser/tt-bio-dev/env/bin/python3
TREES=/home/ttuser/bxf-of3-trees
A_SHA=287dc05c5 B_SHA=e7e289f5f
CARD=${CARD:-0}
OUT=$WT/artifacts/bxf-of3/composite1219
T=28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512
mkdir -p "$OUT"
cd "$WT" || exit 3
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bxf-of3
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=
L=$OUT/abba.log

leg() {  # <mode fast|normal> <tag> <arm A|B> <width>
  local mode=$1 tag=$2 arm=$3 w=$4 sha cache f name rc n
  [ "$arm" = A ] && sha=$A_SHA || sha=$B_SHA
  cache=$TREES/.cache-$sha
  f=""; [ "$mode" = fast ] && f=--fast
  name=$mode-$tag
  mkdir -p "$cache"
  echo "$(date -u +%FT%TZ) start $name arm=$arm sha=$sha width=$w load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$L"
  TT_METAL_CACHE=$cache timeout 3000 "$PY" "$WT/perf/bxf_of3/rate.py" --tree "$TREES/$sha" \
    --data /home/ttuser/spd-data $f --width "$w" --passes 2 --samples 1 --inputs "$T" \
    --out "$OUT/$name.json" > "$OUT/$name.out" 2>&1
  rc=$?
  n=$("$PY" - "$OUT/$name.json" <<'PYEOF'
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    print(sum(len(p.get("folds",[])) for p in d["passes"]))
except Exception:
    print(0)
PYEOF
)
  echo "$(date -u +%FT%TZ) end $name rc=$rc records=$n" >> "$L"
}

for mode in fast normal; do
  leg "$mode" a1 A 1
  leg "$mode" b1 B 6
  leg "$mode" b2 B 6
  leg "$mode" a2 A 1
done
echo "$(date -u +%FT%TZ) COMPOSITE LANE DONE" >> "$L"
