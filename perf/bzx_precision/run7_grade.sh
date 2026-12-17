#!/usr/bin/env bash
# run7: finish the run6 grades. m62 (base, normal) already done in run6 and is reused.
# Fixes two run6 defects: bench.py takes fast mode through the ARM grammar (`name:fast`), not a --fast flag,
# and an arm that dies mid-run (run6 n_prec took a SIGBUS when something else touched card 0) is retried once
# from a clean directory instead of silently leaving the grade unscored.
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run6
CARD=0
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
cd "$WT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

run_arm() { # full arm spec, e.g. n_prec:L=+a+b
  local spec="$1" name="${1%%:*}" out rc try
  out="$RUN/$name/c$CARD"
  if [ -s "$out/done" ]; then echo "$(date -u +%FT%TZ) skip $name (done)"; return 0; fi
  for try in 1 2; do
    rm -rf "$out"; mkdir -p "$out"
    echo "$(date -u +%FT%TZ) start $spec try=$try"
    PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
      TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
      timeout 10800 "$PY" "$WT/perf/spd/bench.py" --model boltz2 --out "$out" \
        --chip $CARD --arm "$spec" --inputs "$IN" --seed 101 --warm 3
    rc=$?
    echo "$(date -u +%FT%TZ) end $name try=$try rc=$rc"
    if [ $rc -eq 0 ]; then date -u +%FT%TZ > "$out/done"; return 0; fi
    sleep 60
  done
  return 1
}

score() { # test arm, mode
  local test="$1" mode="$2"
  [ -s "$RUN/m62/c$CARD/done" ] || { echo "no base m62"; return 1; }
  [ -s "$RUN/$test/c$CARD/done" ] || { echo "no test $test"; return 1; }
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base m62 --test "$test" --mode "$mode" --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_$test.md" 2> "$P/grade_$test.log"
  echo "$(date -u +%FT%TZ) grade $test rc=$?"
  PYTHONPATH="$WT:$DOCKQ" "$PY" "$P/aa_rmsd.py" "$RUN" m62 "$test" > "$P/aa_$test.txt" 2>&1 || true
  python3 "$P/walls.py" "$RUN" "m62,$test" > "$P/walls_$test.txt" 2>&1 || true
}

run_arm "n_prec:L=+triatt_lofi+dit_hifi2+dit_mask8+dit_w8" && score n_prec normal
run_arm "f_prec:fast:L=+triatt_lofi+dit_w8+dit_qkvf_h2"    && score f_prec fast
date -u +%FT%TZ > "$P/run7.done"
echo "$(date -u +%FT%TZ) run7 ALL DONE"
