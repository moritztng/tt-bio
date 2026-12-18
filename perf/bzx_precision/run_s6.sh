#!/usr/bin/env bash
# S6 grade: `dit_cond_grid` + `dit_sigf32` (ONE unit) vs main's shipped Boltz-2 BH normal, 44-fold protocol.
# 11 ground-truth complexes x seeds 101-104 + the l512 no-truth control, 5 samples, traced default.
# Chunked two inputs at a time (run12 shape) so a crash costs one chunk, spread over cards 0, 1, 3
# (card 2 is held by spd-orchestrator).
set -u
WT=/home/ttuser/.coworker/wt/bzx-grade-s6
P=$WT/perf/bzx_precision
RUN=$P/run_s6
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

CHUNKS=("9TH6,9W89" "9W8A,9TY2" "9W3L,9LV4" "9LLG,28VJ" "9HL2,9DBP" "9PCQ,l512")
declare -A SPEC=( [n0]="n0" [s6]="s6:L=+dit_cond_grid+dit_sigf32" )

run_chunk() { # arm idx card
  local arm="$1" i="$2" card="$3" out rc
  out="$RUN/$arm/k$i"
  if [ -s "$out/done" ]; then echo "$(date -u +%FT%TZ) skip $arm/k$i (done)"; return 0; fi
  rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start $arm/k$i [${CHUNKS[$i]}] card=$card"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card \
    TT_BIO_LEASE_HOLDER=worker:bzx-grade-s6 \
    timeout 5400 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $card --arm "${SPEC[$arm]}" --inputs "${CHUNKS[$i]}" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end $arm/k$i card=$card rc=$rc"
  if [ $rc -eq 0 ]; then date -u +%FT%TZ > "$out/done"; return 0; fi
  timeout 150 /home/ttuser/.local/bin/tt-smi -r $card >/dev/null 2>&1
  return 1
}

# phase 1: three cards in parallel, both arms of two chunks each per card (same card grades both arms of a chunk)
( for i in 0 3; do run_chunk n0 $i 0; run_chunk s6 $i 0; done ) & A=$!
( for i in 1 4; do run_chunk n0 $i 1; run_chunk s6 $i 1; done ) & B=$!
( for i in 2 5; do run_chunk n0 $i 3; run_chunk s6 $i 3; done ) & C=$!
wait $A $B $C
echo "$(date -u +%FT%TZ) phase1 done"

# phase 2: sweep anything missing onto card 0, one at a time, two attempts
for arm in n0 s6; do for i in 0 1 2 3 4 5; do
  [ -s "$RUN/$arm/k$i/done" ] && continue
  run_chunk $arm $i 0 || run_chunk $arm $i 0
done; done
echo "$(date -u +%FT%TZ) phase2 done"

missing=0
for arm in n0 s6; do for i in 0 1 2 3 4 5; do
  [ -s "$RUN/$arm/k$i/done" ] || { echo "MISSING $arm/k$i"; missing=1; }
done; done
if [ $missing -eq 0 ]; then
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base n0 --test s6 --mode normal --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_s6.md" 2> "$P/grade_s6.log"
  echo "$(date -u +%FT%TZ) grade.py rc=$?"
  PYTHONPATH="$WT:$DOCKQ" "$PY" "$P/aa_rmsd.py" "$RUN" n0 s6 > "$P/grade_s6_aa.txt" 2>&1 || true
  python3 "$P/walls.py" "$RUN" n0,s6 > "$P/grade_s6_walls.txt" 2>&1 || true
fi
date -u +%FT%TZ > "$P/run_s6.done"
echo "$(date -u +%FT%TZ) run_s6 ALL DONE"
