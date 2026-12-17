#!/usr/bin/env bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
RUN=$P/run6
CARD=0
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
mkdir -p "$RUN"
cd "$WT"

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

echo "$(date -u +%FT%TZ) === Part 1: benchlocked 6-pair ABBA (ab_v4_benchlocked.py) on card $CARD ==="
if [ ! -s "$P/ab_v4/summary.json" ]; then
  bash /home/ttuser/.coworker/scripts/benchlock.sh bzx-precision-graded -- \
    env PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
        TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
        timeout 1800 "$PY" "$P/ab_v4_benchlocked.py"
  echo "$(date -u +%FT%TZ) ab_v4_benchlocked rc=$?"
fi

run_grade_arm() { # arm_name, mode_flag ("" or "--fast"), levers_env
  local arm="$1" mflag="$2" lev="$3"
  local out="$RUN/$arm/c$CARD"
  if [ -s "$out/done" ]; then
    echo "$(date -u +%FT%TZ) skip $arm (already done)"
    return 0
  fi
  mkdir -p "$out"
  echo "$(date -u +%FT%TZ) start grade arm $arm mode=${mflag:-normal} lev=${lev:-default}"
  PYTHONPATH="$WT" TT_BIO_LEVERS="$lev" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 10800 "$PY" "$WT/perf/spd/bench.py" --model boltz2 $mflag --out "$out" \
      --chip $CARD --arm "$arm" --inputs "$IN" --seed 101 --warm 3
  local rc=$?
  echo "$(date -u +%FT%TZ) end grade arm $arm rc=$rc"
  [ $rc -eq 0 ] && date -u +%FT%TZ > "$out/done"
  return $rc
}

echo "$(date -u +%FT%TZ) === Part 2: 44-fold BH accuracy grades (run6) on card $CARD ==="
run_grade_arm m62    ""       ""
run_grade_arm n_prec ""       "+triatt_lofi+dit_hifi2+dit_mask8+dit_w8"
run_grade_arm f_prec "--fast" "+triatt_lofi+dit_w8+dit_qkvf_h2"

if [ -s "$RUN/m62/c$CARD/done" ] && [ -s "$RUN/n_prec/c$CARD/done" ]; then
  echo "$(date -u +%FT%TZ) scoring run6: n_prec vs m62 (--mode normal)"
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base m62 --test n_prec --mode normal --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_n_prec.md" 2> "$P/grade_n_prec.log"
  echo "$(date -u +%FT%TZ) grade n_prec rc=$?"
  PYTHONPATH="$WT:$DOCKQ" "$PY" "$P/aa_rmsd.py" "$RUN" m62 n_prec 2>&1 || true
  python3 "$P/walls.py" "$RUN" m62,n_prec 2>&1 || true
fi

if [ -s "$RUN/m62/c$CARD/done" ] && [ -s "$RUN/f_prec/c$CARD/done" ]; then
  echo "$(date -u +%FT%TZ) scoring run6: f_prec vs m62 (--mode fast)"
  PYTHONPATH="$WT:$DOCKQ" "$PY" perf/spd/grade.py \
    --base m62 --test f_prec --mode fast --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_f_prec.md" 2> "$P/grade_f_prec.log"
  echo "$(date -u +%FT%TZ) grade f_prec rc=$?"
  PYTHONPATH="$WT:$DOCKQ" "$PY" "$P/aa_rmsd.py" "$RUN" m62 f_prec 2>&1 || true
  python3 "$P/walls.py" "$RUN" m62,f_prec 2>&1 || true
fi

date -u +%FT%TZ > "$P/run6.done"
echo "$(date -u +%FT%TZ) run6_grade_and_ab.sh ALL DONE"
