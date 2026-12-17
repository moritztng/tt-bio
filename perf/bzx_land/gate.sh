#!/bin/bash
# bzx-land-s14: release gate arms for the landing branch, chained behind the landing A/B so the card is
# never contended. Boltz-2 accuracy arm first (not timed, no benchlock), then the size ladder for boltz2,
# which is timing-sensitive, under benchlock.
set -u
export BENCHLOCK_WAIT_S=${BENCHLOCK_WAIT_S:-21600}
WT=/home/ttuser/.coworker/wt/bzx-land-s14
OUT=$WT/perf/bzx_land/out
CARD=${CARD:-0}
PY=${PY:-/home/ttuser/scratch/shipflow/venv-0999dae7193c/bin/python}   # the gate refuses tt-bio-dev/env: no assertpy, pyarrow/rdkit outside the declared pins
mkdir -p "$OUT"
cd "$WT" || exit 1
if [ -n "${WAIT_PID:-}" ]; then
  echo "$(date -u +%FT%TZ) waiting for pid $WAIT_PID (landing A/B)"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-land-s14

echo "$(date -u +%FT%TZ) gate boltz2 start"
timeout 14400 $PY scripts/release_gate.py --model boltz2 > "$OUT/gate_boltz2.log" 2>&1
echo "$(date -u +%FT%TZ) gate boltz2 rc=$?"

echo "$(date -u +%FT%TZ) ladder boltz2 start"
/home/ttuser/.coworker/scripts/benchlock.sh bzx-land-s14 -- \
  timeout 14400 $PY scripts/release_gate.py --model size-ladder --size-ladder-models boltz2 \
  > "$OUT/gate_ladder.log" 2>&1
echo "$(date -u +%FT%TZ) ladder boltz2 rc=$?"
