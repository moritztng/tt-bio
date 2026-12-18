#!/bin/bash
# bxf-esmf: does ESMFold2's NORMAL mode take the three levers that fast mode already ships? Runs on qb2
# chip 1, which is clock-guard blocked: an accuracy grade does not read the clock, so the blocked chip is
# the right home for it while qb1 card 3 keeps the timed work. Nothing here is a timed cell.
# g0 = the branch's normal set (_BH_EXTRA: ef2_atom_rope + atom_l1, both bit-exact)
# g1 = g0 + ws_lut2 + ws_psilu + trimul_bres_hifi2 (the graded fast set's three)
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/grade_norm
LOG=$OUT/run.log
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$WT"
echo "=== normal-mode grade start $(date -u +%FT%TZ) pid=$$ at $(git rev-parse --short HEAD) ===" >> "$LOG"
I512=$(awk 'NR>1{printf "%s,", $1}' perf/pfm_accuracy/set512.tsv | sed 's/,$//')
IFULL=$(awk 'NR>1{printf "%s,", $1}' perf/pfm_accuracy/set.tsv | sed 's/,$//')
LEV="+ws_lut2+ws_psilu+trimul_bres_hifi2"
for leg in "s512:g0::$I512" "s512:g1:$LEV:$I512" "full:g0::$IFULL" "full:g1:$LEV:$IFULL"; do
  set_name=${leg%%:*}; rest=${leg#*:}
  arm=${rest%%:*}; rest=${rest#*:}
  lev=${rest%%:*}; inputs=${rest#*:}
  dir="$OUT/$set_name-$arm"
  if [ -s "$dir/bench.jsonl" ] && [ "$(grep -c warm "$dir/bench.jsonl")" -ge 44 ]; then
    echo "=== SKIP complete $set_name-$arm ===" >> "$LOG"; continue
  fi
  spec="$arm"; [ -n "$lev" ] && spec="$arm:L=$lev"
  echo "=== LEG $(date -u +%FT%TZ) $set_name $arm spec=$spec ===" >> "$LOG"
  timeout 21600 "$PY" perf/spd/bench.py --out "$dir" --chip 1 --model esmfold2-fast \
    --arm "$spec" --inputs "$inputs" --warm 4 --seed 101 --samples 5 >> "$LOG" 2>&1
  echo "=== LEG rc=$? $(date -u +%FT%TZ) $set_name $arm ===" >> "$LOG"
done
echo "=== normal grade ALL DONE $(date -u +%FT%TZ) ===" >> "$LOG"
