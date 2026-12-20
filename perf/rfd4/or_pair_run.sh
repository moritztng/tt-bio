#!/bin/bash
# or_pair_run.sh OUTDIR CACHEDIR [ARMS...]  (TREE set by run_cell.sh): whole-design 336-in-352 b4 ABBA
# that alternates arms INSIDE one pool cell on one chip (D-rfn-252), one process per arm so no
# ProgramDescriptor or trace state bleeds across arms.
#
# Supported arm names:
#   base   - default outer_residual (GRAN=4, WFL=0, ACC4=0, STATS_FAST=0)
#   acc4w  - GRAN=12, ACC4=1, WFL=1, STATS_FAST=0 (bit-exact)
#   acc4wp - GRAN=12, ACC4=1, WFL=1, FAST_PJ=1 (bit-exact)
#   sf1    - GRAN=12, ACC4=1, WFL=0, STATS_FAST=1 (two-pass accurate)
#   sf1w   - GRAN=12, ACC4=1, WFL=1, STATS_FAST=1 (two-pass accurate + write flush)
#   sf4w   - GRAN=12, ACC4=1, WFL=1, STATS_FAST=4 (fused two-pass HiFi4 xc^2 + write flush)
#   sf4wp  - GRAN=12, ACC4=1, WFL=1, FAST_PJ=1, STATS_FAST=4 (fused two-pass exact 1/C + fast pj + write flush)
#   sf5w   - GRAN=12, ACC4=1, WFL=1, STATS_FAST=5 (fused two-pass LoFi xc^2 + write flush)
#   sf6w   - GRAN=12, ACC4=1, WFL=1, STATS_FAST=6, FAST_PJ=1 (one-pass exact fp32 1/C + hi/lo TF32 split)
#   sf7w   - GRAN=12, ACC4=1, WFL=1, STATS_FAST=7, FAST_PJ=1 (same as sf6w with LoFi x*x)
#   nostat - TT_BIO_LEVERS=-trimul_t1_stats, GRAN=12, ACC4=1, WFL=1
set -u
O=${1:?outdir}; C=${2:?cache}; shift 2
T=${TREE:?TREE unset}
ARMS=${*:-"base sf1 sf1 base base sf1 sf1 base"}
SPEC=${SPEC:-$T/perf/dsfix/fixtures/rfd4_S336.yaml}
A="--spec $SPEC --weights nvidia/RFD4-Proteina --part wh --shared-box
   --max-foreign-cores 60 --batch 4 --batches 1 --max-attempts 1 --seed 1000"

set_arm_env() {
  unset TT_BIO_OR_GRAN TT_BIO_OR_WFL TT_BIO_OR_DST2 TT_BIO_OR_ACC4 TT_BIO_OR_STATS_FAST TT_BIO_OR_FAST_PJ TT_BIO_LEVERS
  case "$1" in
    base)   ;;
    acc4w)  export TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_WFL=1 ;;
    acc4wp) export TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_WFL=1 TT_BIO_OR_FAST_PJ=1 ;;
    sf1)    export TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_STATS_FAST=1 ;;
    sf1w)   export TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_WFL=1 TT_BIO_OR_STATS_FAST=1 ;;
    sf4w)   export TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_WFL=1 TT_BIO_OR_STATS_FAST=4 ;;
    sf4wp)  export TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_WFL=1 TT_BIO_OR_FAST_PJ=1 TT_BIO_OR_STATS_FAST=4 ;;
    sf5w)   export TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_WFL=1 TT_BIO_OR_STATS_FAST=5 ;;
    sf6w)   export TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_WFL=1 TT_BIO_OR_STATS_FAST=6 TT_BIO_OR_FAST_PJ=1 ;;
    sf7w)   export TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_WFL=1 TT_BIO_OR_STATS_FAST=7 TT_BIO_OR_FAST_PJ=1 ;;
    nostat) export TT_BIO_LEVERS=-trimul_t1_stats TT_BIO_OR_GRAN=12 TT_BIO_OR_ACC4=1 TT_BIO_OR_WFL=1 ;;
    *) echo "unknown arm: $1" >&2; return 2 ;;
  esac
}

one() {
  rm -rf "$2"; mkdir -p "$2"
  python3 -c 'import json, os, sys; c = sys.argv[1]
print(c, json.load(open(os.path.expanduser("~/spd/galaxy/umd2node.json"))).get(c, "?"))' \
    "${TT_VISIBLE_DEVICES:?TT_VISIBLE_DEVICES unset}" > "$2/chip" 2>/dev/null || echo "$TT_VISIBLE_DEVICES ?" > "$2/chip"
  set_arm_env "$1" || exit $?
  echo "$(date -u +%FT%TZ) run ${2##*/} chip $TT_VISIBLE_DEVICES env=$(env | grep '^TT_BIO_' | sort | tr '\n' ' ')" >> "$O/pair.log"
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
