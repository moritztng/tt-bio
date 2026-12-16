#!/bin/bash
# bzx-land-s14: the four levers change which trimul/transition paths fire at every rung, so the p300c
# boltz2 ladder baseline is re-recorded (RELEASING.md), at the qb2 host cap of 5 threads, then the ladder
# check runs against the new record at the same cap. Both under benchlock.
set -u
export BENCHLOCK_WAIT_S=${BENCHLOCK_WAIT_S:-21600}
WT=/home/ttuser/.coworker/wt/bzx-land-s14
OUT=$WT/perf/bzx_land/out
CARD=${CARD:-0}
PY=${PY:-/home/ttuser/scratch/shipflow/venv-0999dae7193c/bin/python}
cd "$WT" || exit 1
export PYTHONPATH="$WT" OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 NUMEXPR_NUM_THREADS=5
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-land-s14
for leg in record check; do
  extra=; [ $leg = record ] && extra=--size-ladder-record
  echo "$(date -u +%FT%TZ) ladder $leg start"
  /home/ttuser/.coworker/scripts/benchlock.sh bzx-land-s14 -- \
    timeout 14400 $PY scripts/release_gate.py --model size-ladder --size-ladder-models boltz2 \
    --host-threads 5 $extra > "$OUT/gate_ladder_$leg.log" 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) ladder $leg rc=$rc"; [ $rc = 0 ] || exit $rc
done
