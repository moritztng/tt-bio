#!/bin/bash
# Untimed 44-fold BH normal accuracy grade of settled S5 (atom_mod v2 + _sig_memo leak fix, commit 03f7342cb)
# vs run5/m0 (origin/main f71212d44 BH normal). Runs on qb2 card 2 (worker grant).
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
S5=$P/s5_tree
RUN=$P/run5
CARD=2
PY=/home/ttuser/tt-bio-dev/env/bin/python
DOCKQ=/home/ttuser/dockqenv/lib/python3.12/site-packages
IN="9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ,l512"
cd "$S5"

echo "$(date -u +%FT%TZ) === S5 44-fold BH normal grade on card $CARD ==="
PYTHONPATH="$S5" "$PY" -c "import tt_bio, tt_bio.tenstorrent as T; assert tt_bio.__file__.startswith(\"$S5/\"), tt_bio.__file__; assert \"self._s_o = None\" in open(T.__file__).read(); print(\"VERIFIED tt_bio:\", tt_bio.__file__)" || exit 1

if [ ! -s "$RUN/s5/c$CARD/done" ]; then
  echo "$(date -u +%FT%TZ) start grade arm s5 (atom_mod v2 03f7342cb)"
  PYTHONPATH="$S5" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 10800 "$PY" "$S5/perf/spd/bench.py" --model boltz2 --out "$RUN/s5/c$CARD" \
      --chip $CARD --arm s5 --inputs "$IN" --seed 101 --warm 3
  rc=$?
  echo "$(date -u +%FT%TZ) end grade arm s5 rc=$rc"
  [ $rc -eq 0 ] && date -u +%FT%TZ > "$RUN/s5/c$CARD/done"
fi

if [ -s "$RUN/m0/c0/done" ] && [ -s "$RUN/s5/c$CARD/done" ]; then
  echo "$(date -u +%FT%TZ) scoring run5 (s5 vs m0, --mode normal)"
  cd "$WT"
  PYTHONPATH="$WT:$DOCKQ" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$PY" perf/spd/grade.py \
    --base m0 --test s5 --mode normal --data /home/ttuser/spd-data "$RUN" \
    > "$P/grade_s5.md" 2> "$P/grade_s5.log"
  echo "$(date -u +%FT%TZ) grade.py rc=$?"
  PYTHONPATH="$WT:$DOCKQ" OMP_NUM_THREADS=4 "$PY" "$P/aa_rmsd.py" "$RUN" m0 s5 2>&1 || true
  python3 "$P/walls.py" "$RUN" m0,s5 2>&1 || true
fi
echo "$(date -u +%FT%TZ) run_s5_grade.sh DONE"
