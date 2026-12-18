#!/usr/bin/env bash
# bxf-esmf: normal-mode pLDDT screen. The two-set grade says the Blackhole normal group costs
# -0.0089 mean pLDDT (CI excludes 0, bar 0.005) while the SAME group passes both sets in fast mode,
# where the bar is 0.03. So one or more levers in _BH_NORMAL_EXTRA is confidence-costly in normal mode
# and has to come out. Each arm subtracts one candidate from the branch default and folds the three
# complexes that dropped most in the full-normal leg (9HL2 -0.0236, 9W8A -0.0152, 28VJ -0.0146), same
# seeds 101-105 as the grade legs, so the reference pLDDT is the stored g0 leg: no re-run of the base.
# pLDDT comes straight out of bench.jsonl (samples_conf), so nothing has to be fetched or scored on pc.
set -u
CHIP="$1"; shift
WT=/home/ttuser/bzg/bxf-esmf/wt12          # unchanged on purpose: the g0 reference legs were folded by it
OUT=/home/ttuser/bzg/bxf-esmf/screen19
DATA=/home/ttuser/bzg/spd-data
source /home/ttuser/bzg/env/bin/activate
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$WT"
cd "$WT"
PANEL=9HL2,9W8A,28VJ

for arm in "$@"; do
  name=${arm%%:*}; sub=${arm#*:}
  dir="$OUT/$name"
  # A complete arm is 3 complexes x 5 seeds = 15 reps of which 12 are warm; test the number that can
  # actually be reached (the grade harness tested >= 55 on a 45-warm leg and would have re-folded it).
  if [ -s "$dir/bench.jsonl" ] && [ "$(grep -c warm "$dir/bench.jsonl")" -ge 12 ]; then
    echo "=== SKIP complete $dir ==="; continue
  fi
  spec="$name:L=$sub"; [ "$sub" = NONE ] && spec="$name"
  echo "=== ARM $(date -u +%FT%TZ) chip=$CHIP $name spec=$spec ==="
  timeout 5400 python3 perf/spd/bench.py --out "$dir" --chip "$CHIP" --model esmfold2-fast \
    --data "$DATA" --arm "$spec" --inputs "$PANEL" --warm 4 --seed 101 --samples 5
  echo "=== ARM rc=$? $(date -u +%FT%TZ) $name ==="
done
echo "=== SCREEN19 QUEUE DONE $(date -u +%FT%TZ) chip=$CHIP ==="
