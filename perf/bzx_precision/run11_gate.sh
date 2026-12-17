#!/usr/bin/env bash
# run11: release gate for the --fast change (3988ed837). Waits for run10 to free card 3, then runs the Boltz-2
# accuracy gate in fast mode (the mode this commit changes) and in normal mode (must be untouched).
set -u
WT=/home/ttuser/.coworker/wt/bzx-precision-graded
P=$WT/perf/bzx_precision
CARD=3
PY=/home/ttuser/tt-bio-dev/env/bin/python
cd "$WT"
for i in $(seq 1 120); do [ -s "$P/run10.done" ] && break; sleep 30; done
for arm in fast normal; do
  extra=""; [ "$arm" = fast ] && extra="--fast"
  echo "$(date -u +%FT%TZ) gate $arm start"
  PYTHONPATH="$WT" TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD \
    TT_BIO_LEASE_HOLDER=worker:bzx-precision-graded \
    timeout 7200 "$PY" scripts/release_gate.py --model boltz2 $extra --load-ceiling 40 \
    > "$P/gate_$arm.log" 2>&1
  rc=$?   # on its own line: in `echo "$(date) rc=$?"` bash runs the substitution first, so $? is date's status
  echo "$(date -u +%FT%TZ) gate $arm rc=$rc"
done
date -u +%FT%TZ > "$P/run11.done"
