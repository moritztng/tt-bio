#!/usr/bin/env bash
# run12: regrade n_lofi (NORMAL + triatt_lofi). run9 lost it twice to SIGBUS on card 2 (25 min and 15 min of
# card time thrown away each time, different complexes both times, no tenstorrent line in dmesg). Two fixes:
# chunk the 12 inputs into 6 pairs so a crash costs one chunk, not the run, and spread the chunks over three
# cards (1, 3 and the freshly reset 2) so the run also tells us whether card 2 alone is the flaky one.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run6
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
SPEC="n_lofi:L=+triatt_lofi"
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

CHUNKS=("9TH6,9W89" "9W8A,9TY2" "9W3L,9LV4" "9LLG,28VJ" "9HL2,9DBP" "9PCQ,l512")

run_chunk() { # idx card
  local i="$1" card="$2" out rc
  out="$RUN/n_lofi/k$i"
  if [ -s "$out/done" ]; then echo "$(date -u +%FT%TZ) skip chunk $i (done)"; return 0; fi
  rm -rf "$out"; mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start chunk $i [${CHUNKS[$i]}] card=$card"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 5400 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
      --chip $card --arm "$SPEC" --inputs "${CHUNKS[$i]}" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end chunk $i card=$card rc=$rc"
  if [ $rc -eq 0 ]; then date -u +%FT%TZ > "$out/done"; return 0; fi
  timeout 150 /home/ttuser/.local/bin/tt-smi -r $card >/dev/null 2>&1
  return 1
}

# phase 1: three cards in parallel, two chunks each
( run_chunk 0 1; run_chunk 3 1 ) & A=$!
( run_chunk 1 3; run_chunk 4 3 ) & B=$!
( run_chunk 2 2; run_chunk 5 2 ) & C=$!
wait $A $B $C
echo "$(date -u +%FT%TZ) phase1 done"

# phase 2: sweep anything still missing onto card 1, one at a time, two attempts
for i in 0 1 2 3 4 5; do
  [ -s "$RUN/n_lofi/k$i/done" ] && continue
  run_chunk $i 1 || run_chunk $i 1
done
echo "$(date -u +%FT%TZ) phase2 done"

missing=0
for i in 0 1 2 3 4 5; do [ -s "$RUN/n_lofi/k$i/done" ] || { echo "MISSING chunk $i"; missing=1; }; done
if [ $missing -eq 0 ]; then
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base m62 --test n_lofi --mode normal --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_n_lofi.md" 2> "$P/grade_n_lofi.log"
  echo "$(date -u +%FT%TZ) grade n_lofi rc=$?"
fi
date -u +%FT%TZ > "$P/run12.done"
echo "$(date -u +%FT%TZ) run12 ALL DONE"
