#!/usr/bin/env bash
# bxf-of3: served-path rate cell (perf/bxf_of3/served_rate.py), tree A vs tree B on one chip, one mode,
# W/A/B/B/A. The W run on A is discarded, so the on-disk kernel cache is warm for every timed arm.
# Usage: of3_served_abba.sh <chip> <fast|normal> <tree A> <tree B> <outdir> <harness tree> <python> <data> <threads>
set -u
CHIP=$1 MODE=$2 TA=$3 TB=$4 O=$5 H=$6 PY=$7 DATA=$8 THR=$9
mkdir -p "$O"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR OPENBLAS_NUM_THREADS=$THR NUMEXPR_NUM_THREADS=$THR
IN=9TH6_512,9W89_512,9W8A_512,9TY2_512,9W3L_512,9LV4_512,28VJ_512
L=$O/c$CHIP-$MODE.driver.log
run() {  # <tag> <tree>
  local F=""; [ "$MODE" = fast ] && F=--fast
  echo "$(date -u +%FT%TZ) start $1 $(git -C "$2" rev-parse --short HEAD)" >> "$L"
  timeout 3300 "$PY" "$H/perf/bxf_of3/served_rate.py" --tree "$2" --data "$DATA" --inputs $IN --card "$CHIP" $F \
    --out "$O/c$CHIP-$MODE-$1.json" > "$O/c$CHIP-$MODE-$1.out" 2>&1
  echo "$(date -u +%FT%TZ) end $1 rc=$? $(grep RATE "$O/c$CHIP-$MODE-$1.out")" >> "$L"
}
run W "$TA"
run A1 "$TA"
run B1 "$TB"
run B2 "$TB"
run A2 "$TA"
echo "$(date -u +%FT%TZ) SERVED LANE DONE" >> "$L"
