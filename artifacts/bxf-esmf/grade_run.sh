#!/bin/bash
# bxf-esmf: accuracy folds for the Blackhole fast-stack candidate, ESMFold2-Fast --fast, 512 aa and full 11-set.
# base f0 = the mode's own set on this branch (already carries the bit-exact ef2_atom_rope + atom_l1).
# test f1 = f0 + ws_lut2 + ws_psilu + trimul_bres_hifi2, the three levers whose digest moves.
# No benchlock: these legs are graded on structure, not time, so co-tenants cannot corrupt them.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/grade
LOG=$OUT/run.log
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# bench.py sits in perf/spd, so sys.path[0] is perf/spd and a bare "import tt_bio" takes the INSTALLED
# /home/ttuser/tt-bio-dev/tt_bio (no host_controller there), not this branch. PYTHONPATH pins the worktree.
export PYTHONPATH="$WT"

I512=$(awk 'NR>1{printf "%s,", $1}' perf/pfm_accuracy/set512.tsv | sed 's/,$//')
IFULL=$(awk 'NR>1{printf "%s,", $1}' perf/pfm_accuracy/set.tsv | sed 's/,$//')
echo "=== grade start $(date -u +%FT%TZ) pid=$$ git $(git rev-parse --short HEAD) ===" >> "$LOG"
echo "512: $I512" >> "$LOG"
echo "full: $IFULL" >> "$LOG"

STACK="ws_lut2+ws_psilu+trimul_bres_hifi2"
for leg in "s512:f0::$I512" "s512:f1:+$STACK:$I512" "full:f0::$IFULL" "full:f1:+$STACK:$IFULL"; do
  set_name=${leg%%:*}; rest=${leg#*:}
  arm=${rest%%:*}; rest=${rest#*:}
  lev=${rest%%:*}; inputs=${rest#*:}
  dir="$OUT/$set_name-$arm"
  if [ -s "$dir/bench.jsonl" ] && [ "$(grep -c warm "$dir/bench.jsonl")" -ge 44 ]; then
    echo "=== SKIP complete $set_name-$arm ===" >> "$LOG"; continue
  fi
  spec="$arm:fast"
  [ -n "$lev" ] && spec="$arm:L=$lev:fast"
  echo "=== LEG $(date -u +%FT%TZ) $set_name $arm spec=$spec ===" >> "$LOG"
  timeout 9000 "$PY" perf/spd/bench.py --out "$dir" --chip 3 --model esmfold2-fast \
    --arm "$spec" --inputs "$inputs" --warm 4 --seed 101 --samples 5 >> "$LOG" 2>&1
  echo "=== LEG rc=$? $(date -u +%FT%TZ) $set_name $arm ===" >> "$LOG"
done
echo "=== grade ALL DONE $(date -u +%FT%TZ) ===" >> "$LOG"
