#!/bin/bash
# pair_run.sh OUTDIR CACHEDIR [ARMS...]  (TREE set by run_cell.sh): whole-design 336-in-352 b4 ABBA that
# alternates arms INSIDE one cell on one chip.
#
# The first attempt ran each arm as its own pool cell. That is confounded: two base cells 2.5 h apart on
# different chips differed by 0.40 s a batch of 4 (64.80 vs 65.21) while the lever is worth 0.34, and .108 is a
# shared box whose foreign load swings between cells. Alternating base/wide/base/... in one cell on one chip,
# each run on the same seed so the work is identical, makes every neighbouring pair a difference measured
# minutes apart under the same load, and the mean of four such pairs cancels drift.
#
# One run.py process an arm, because a captured trace bakes the matmul program in: flipping the lever inside a
# process would replay the program captured under the other arm.
set -u
O=${1:?outdir}; C=${2:?cache}; shift 2
T=${TREE:?TREE unset}
ARMS=${*:-"base wide base wide base wide base wide"}
A="--spec $T/perf/dsfix/fixtures/rfd4_S336.yaml --weights nvidia/RFD4-Proteina --part wh --shared-box
   --max-foreign-cores 60 --batch 4 --batches 1 --max-attempts 1 --seed 1000"
i=0
for arm in $ARMS; do
  i=$((i + 1)); d=$O/r$i-$arm
  [ -f "$d/done" ] && continue          # a cell cut at its cap resumes at the first unfinished run
  rm -rf "$d"; mkdir -p "$d"
  if [ "$arm" = wide ]; then export TT_BIO_LEVERS=+tok_mm_wide; else unset TT_BIO_LEVERS; fi
  echo "$(date -u +%FT%TZ) run $i $arm levers='${TT_BIO_LEVERS:-}'" >> "$O/pair.log"
  env TT_BIO_CACHE="$C" BOLTZ_CACHE="$C" HF_HOME="$C/huggingface" \
    python "$T/perf/rfd4/fair/run.py" $A --out "$d" || exit $?
  touch "$d/done"
done
