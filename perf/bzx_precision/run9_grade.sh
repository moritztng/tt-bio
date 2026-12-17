#!/usr/bin/env bash
# run9: n_prec FAILED the normal bar (dockq CI [-0.0176,-0.0001] excludes 0, pose median 1.587 A vs 1.564 A floor).
# Split it in two so the cost is attributed instead of guessed: trunk half (triatt_lofi) and token-DiT half
# (dit_hifi2+dit_mask8+dit_w8), each graded alone against the same completed m62 base. Arms run in parallel on
# two free cards (2 = our grant, 1 = idle sibling); grade accuracy does not depend on host quiet, only timing does.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run6
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

run_arm() { # spec card
  local spec="$1" card="$2" name="${1%%:*}" out rc try
  out="$RUN/$name/c$card"
  if [ -s "$out/done" ]; then echo "$(date -u +%FT%TZ) skip $name (done)"; return 0; fi
  for try in 1 2; do
    rm -rf "$out"; mkdir -p "$out"
    echo "$(date -u +%FT%TZ) start $spec card=$card try=$try"
    PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$card TT_BIO_LEASE_CARDS=$card \
      TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
      timeout 10800 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
        --chip $card --arm "$spec" --inputs "$IN" --seed 101 --warm 3
    rc=$?
    echo "$(date -u +%FT%TZ) end $name try=$try rc=$rc"
    if [ $rc -eq 0 ]; then date -u +%FT%TZ > "$out/done"; return 0; fi
    sleep 60
  done
  return 1
}

score() { # test mode
  local test="$1" mode="$2"
  [ -s "$RUN/m62/c0/done" ] || { echo "no base m62"; return 1; }
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base m62 --test "$test" --mode "$mode" --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_$test.md" 2> "$P/grade_$test.log"
  echo "$(date -u +%FT%TZ) grade $test rc=$?"
}

( run_arm "n_lofi:L=+triatt_lofi" 2 && score n_lofi normal ) &
A=$!
( run_arm "n_w8:L=+dit_hifi2+dit_mask8+dit_w8" 1 && score n_w8 normal ) &
B=$!
wait $A; echo "arm n_lofi rc=$?"
wait $B; echo "arm n_w8 rc=$?"
date -u +%FT%TZ > "$P/run9.done"
echo "$(date -u +%FT%TZ) run9 ALL DONE"
