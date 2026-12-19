#!/usr/bin/env bash
# bxf-of3: served-path rate cell (perf/bxf_of3/served_rate.py) over any number of trees on one chip, one mode.
# The arm list is run in the order given (e.g. W A B C C B A); W is a discarded warm run.
# Usage: of3_served_cell.sh <chip> <fast|normal> <outdir> <harness tree> <python> <data> <threads> <tag=tree>...
set -u
CHIP=$1 MODE=$2 O=$3 H=$4 PY=$5 DATA=$6 THR=$7; shift 7
mkdir -p "$O"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR OPENBLAS_NUM_THREADS=$THR NUMEXPR_NUM_THREADS=$THR
IN=9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,28VJ_512
L=$O/c$CHIP-$MODE.driver.log
F=""; [ "$MODE" = fast ] && F=--fast
for arm in "$@"; do
  tag=${arm%%=*} tree=${arm#*=}
  echo "$(date -u +%FT%TZ) start $tag $(git -C "$tree" rev-parse --short HEAD)" >> "$L"
  timeout 3300 "$PY" "$H/perf/bxf_of3/served_rate.py" --tree "$tree" --data "$DATA" --inputs $IN --card "$CHIP" $F \
    --out "$O/c$CHIP-$MODE-$tag.json" > "$O/c$CHIP-$MODE-$tag.out" 2>&1
  echo "$(date -u +%FT%TZ) end $tag rc=$? $(grep RATE "$O/c$CHIP-$MODE-$tag.out")" >> "$L"
done
echo "$(date -u +%FT%TZ) SERVED LANE DONE" >> "$L"
