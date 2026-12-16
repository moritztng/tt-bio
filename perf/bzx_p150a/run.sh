#!/bin/bash
# bzx-p150a-cell: the S1+S4 landing, re-measured on qb1 p150a. Three legs, one card, chained so they never
# contend: (1) page-cell A/B, main 7d75d7e0a default vs the same default without the four levers. The only
# runtime diff between main and the pre-land sha f1f9b7056 is that lever list in tt_bio/boltz2.py, so the OFF
# arm is the pre-land default, in one process. Traced, warm, instrument off, 4 ABBA pairs, AICLK sampled during
# every fold, under benchlock. (2) p150a boltz2 ladder re-record into the fragment at the p150a cap of 8
# threads (a monolith record is invisible to the check). (3) ladder check against that record.
set -u
export BENCHLOCK_WAIT_S=${BENCHLOCK_WAIT_S:-21600}
WT=/home/ttuser/.coworker/wt/bzx-p150a-cell
OUT=$WT/perf/bzx_p150a/out
CARD=${CARD:-0}
GATE_PY=/home/ttuser/scratch/shipflow/venv-0999dae7193c/bin/python
mkdir -p "$OUT/ab"
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-p150a-cell
if [[ " ${LEGS:-ab record check} " == *" ab "* ]]; then
  echo "$(date -u +%FT%TZ) ab start card=$CARD"
  /home/ttuser/.coworker/scripts/benchlock.sh bzx-p150a-cell -- \
    timeout 5400 /home/ttuser/tt-bio-dev/env/bin/python perf/of3_4xpd/xmodel_ab.py \
      --model boltz2 --tree "$WT" --size 512 --trace --repeat ${REPEAT:-4} \
      --ab-lever trimul_t1,ws_l1dest,dit_shoist,adaln_at \
      --label p150a --out "$OUT/ab/ab.json" > "$OUT/ab.log" 2>&1
  echo "$(date -u +%FT%TZ) ab rc=$?"
fi
export PYTHONPATH="$WT" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
for leg in ${LEGS:-ab record check}; do
  [ $leg = ab ] && continue
  extra=; [ $leg = record ] && extra="--size-ladder-record --size-ladder-fragment"
  echo "$(date -u +%FT%TZ) ladder $leg start"
  # Queue behind the release gate card lock too: benchlock alone let a shipflow leg open card 0 mid-record (11:58Z).
  flock /home/ttuser/spd_qb1_card$CARD.lock /home/ttuser/.coworker/scripts/benchlock.sh bzx-p150a-cell -- \
    timeout 14400 $GATE_PY scripts/release_gate.py --model size-ladder --size-ladder-models boltz2 \
    --host-threads 8 $extra > "$OUT/ladder_$leg.log" 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) ladder $leg rc=$rc"; [ $rc = 0 ] || exit $rc
done
