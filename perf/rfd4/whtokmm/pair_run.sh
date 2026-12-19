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
# A pair is the unit that survives a cut, not a run. The pool recalls chips under running cells (the whole .108
# pool was recalled at 12:34Z on 2026-12-19), and a resumed cell lands on whatever chip is free; resuming at the
# first unfinished run would put a pair's two halves on two chips, which is the confound this script exists to
# remove. So a pair is skipped only when both halves are done ON ONE CHIP, otherwise both are re-run here.
one() {  # one ARM DIR: a single whole-design run of one arm, tagged "<chip> <device node>" so the reader can
         # check a pair shares a chip and sample that node's clock (the pool's UMD -> node map, read at run time)
  rm -rf "$2"; mkdir -p "$2"
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "${TT_VISIBLE_DEVICES:?TT_VISIBLE_DEVICES unset}" > "$2/chip" 2>/dev/null || echo "$TT_VISIBLE_DEVICES ?" > "$2/chip"
  if [ "$1" = wide ]; then export TT_BIO_LEVERS=+tok_mm_wide; else unset TT_BIO_LEVERS; fi
  echo "$(date -u +%FT%TZ) run ${2##*/} chip $TT_VISIBLE_DEVICES levers='${TT_BIO_LEVERS:-}'" >> "$O/pair.log"
  env TT_BIO_CACHE="$C" BOLTZ_CACHE="$C" HF_HOME="$C/huggingface" \
    python "$T/perf/rfd4/fair/run.py" $A --out "$2" || exit $?
  touch "$2/done"
}
set -- $ARMS
i=0
while [ $# -ge 2 ]; do
  d1=$O/r$((i + 1))-$1; d2=$O/r$((i + 2))-$2; i=$((i + 2))
  if ! { [ -f "$d1/done" ] && [ -f "$d2/done" ] && cmp -s "$d1/chip" "$d2/chip"; }; then
    one "$1" "$d1"; one "$2" "$d2"
  fi
  shift 2
done
