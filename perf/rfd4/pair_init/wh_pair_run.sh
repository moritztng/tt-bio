#!/bin/bash
# wh_pair_run.sh OUTDIR CACHEDIR [ARMS...]  (TREE set by run_cell.sh):
# Whole-design paired WH 336-in-352 b4 ABBA alternating baseline vs +rfd4_pair_init on one chip.
set -u
O=${1:?outdir}; C=${2:?cache}; shift 2
T=${TREE:?TREE unset}
ARMS=${*:-"base new new base"}
A="--spec $T/perf/dsfix/fixtures/rfd4_S336.yaml --weights nvidia/RFD4-Proteina --part wh --shared-box
   --max-foreign-cores 60 --batch 4 --batches 1 --max-attempts 1 --seed 1000"

one() {
  local arm=$1 dir=$2
  rm -rf "$dir"; mkdir -p "$dir"
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "${TT_VISIBLE_DEVICES:?TT_VISIBLE_DEVICES unset}" > "$dir/chip" 2>/dev/null || echo "$TT_VISIBLE_DEVICES ?" > "$dir/chip"
  if [ "$arm" = new ]; then
    export TT_BIO_LEVERS="+rfd4_pair_init"
  else
    unset TT_BIO_LEVERS
  fi
  echo "$(date -u +%FT%TZ) run ${dir##*/} chip $TT_VISIBLE_DEVICES levers='${TT_BIO_LEVERS:-}'" >> "$O/pair.log"
  env TT_BIO_CACHE="$C" BOLTZ_CACHE="$C" HF_HOME="$C/huggingface" PYTHONPATH="$T:$T/perf" \
    python "$T/perf/rfd4/fair/run.py" $A --quiet-timeout 0 --out "$dir" || exit $?
  touch "$dir/done"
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
