#!/bin/bash
# Functional + multi-size OOM smoke for step-scoped / plain token-DiT low-fidelity levers on Galaxy .33.
# Five chips, all disjoint from abba-w8 (18-23,25) and abba-w16 (0,1,2,29):
#
#   chip 6   n0        then sphi      -- contamination gate: forced-hi dit_sp must match n0 bit-exactly
#   chip 7   lo        then splo      -- forced-lo dit_sp vs plain dit_hifi2+dit_w8+dit_qkvf_h2 at 512
#   chip 13  sizesA_lo then sizesA_sp -- 256 (l256) and 512 (9TH6_512), plain lo vs dit_sp (0 OOM + bit-exact)
#   chip 27  sizesB_lo then sizesB_sp -- 1024 (l1024) and 1536 (l1536), plain lo vs dit_sp (0 OOM + bit-exact)
#   chip 15  sp                       -- unforced dit_sp at 512 (matches lo and splo when lever=dit_sp1000)
#
#   bash smoke.sh [lever]      lever defaults to dit_sp1000; TREE=<dir> picks the tree (default sweep-tree).
#
# No timing is claimed from this run: five chips fold concurrently alongside ABBA.
set -u
R=/home/ttuser/bzg/bzg-dit-stepprec; T=${TREE:-sweep-tree}
LEV=${1:-dit_sp1000}
S=${SMOKE_DIR:-$R/smoke-$LEV}
PY=/home/ttuser/bzg/env/bin/python
DATA=/home/ttuser/bzg/bzg-main-grade/spd-data
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
. $R/$T/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
SEED=101
mkdir -p "$S"
rm -f "$R/STOPPED-smoke" "$S/ALLDONE"

log() { echo "$(date -u +%FT%TZ) $*"; }

run1() {   # run1 <name> <chip> <inputs> <levers> [extra env ...]
  local name=$1 c=$2 inputs=$3 lv=$4; shift 4
  local out=$S/$name
  [ -e "$R/STOPPED-smoke" ] && { log "$name: STOPPED"; return 3; }
  mkdir -p "$out"
  [ -d "$R/mcache/c$c" ] || { mkdir -p "$R/mcache"; cp -a "$SEED_CACHE" "$R/mcache/c$c" 2>/dev/null || mkdir -p "$R/mcache/c$c"; }
  local rc=1 try
  for try in 1 2 3; do
    ( cd "$R/$T" && env TT_BIO_LEVERS="$lv" "$@" PYTHONPATH="$R/$T" TT_METAL_CACHE="$R/mcache/c$c" \
        TT_VISIBLE_DEVICES="$c" TT_BIO_LEASE_CARDS="$c" TT_BIO_LEASE_HOLDER=worker:bzg-dit-stepprec \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        timeout 5400 $PY perf/spd/bench.py --model boltz2 --data "$DATA" --out "$out" --chip "$c" \
        --arm "$name" --inputs "$inputs" --warm 1 --seed "$SEED" > "$out/bench.log.$try" 2>&1 )
    rc=$?
    [ $rc -eq 0 ] && { cp "$out/bench.log.$try" "$out/bench.log"; break; }
    [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
    grep -q "active ethernet core" "$out/bench.log.$try" && flock /tmp/bzg-reset.lock \
      env PATH=/home/ttuser/bzg/env/bin:$PATH timeout 300 tt-smi -r "$c" >> "$out/reset.log" 2>&1
    cp "$out/bench.log.$try" "$out/bench.log"
    log "$name chip $c try $try rc=$rc, retrying"
  done
  echo "rc=$rc $(date -u +%FT%TZ)" > "$out/status"
  log "$name chip $c rc=$rc"
  return $rc
}

watch_pod() {
  while [ ! -e "$S/ALLDONE" ]; do
    if f=$(foreign); then
      log "FOREIGN: $f -- stopping"; echo "$f" > "$R/STOPPED-smoke"
      pkill -INT -f "bench[.]py --model boltz2 --data $DATA --out $S" || true
      sleep 20
      pkill -9 -f "bench[.]py --model boltz2 --data $DATA --out $S" || true
      return
    fi
    sleep 60
  done
}

why=$(foreign) && { log "refused: $why"; exit 3; }
log "smoke start, lever=$LEV tree=$T md5 $(md5sum $R/$T/tt_bio/tenstorrent.py | cut -c1-8)"
watch_pod &
WP=$!

LV_N0="-diff_lanes"
LV_SP="-diff_lanes+$LEV"
LV_LO="-diff_lanes+dit_hifi2+dit_w8+dit_qkvf_h2"

( run1 n0        6  9TH6_512        "$LV_N0"; run1 sphi      6  9TH6_512        "$LV_SP" TT_BIO_DIT_STEPPREC_ARM=hi ) &
( run1 lo        7  9TH6_512        "$LV_LO"; run1 splo      7  9TH6_512        "$LV_SP" TT_BIO_DIT_STEPPREC_ARM=lo ) &
( run1 sizesA_lo 13 l256,9TH6_512   "$LV_LO"; run1 sizesA_sp 13 l256,9TH6_512   "$LV_SP" ) &
( run1 sizesB_lo 27 l1024,l1536     "$LV_LO"; run1 sizesB_sp 27 l1024,l1536     "$LV_SP" ) &
( run1 sp        15 9TH6_512        "$LV_SP" ) &
# Wait for worker subshells only — bare `wait` also waits on $WP, which loops until ALLDONE (deadlock).
wait $(jobs -p | grep -v "^$WP$")

touch "$S/ALLDONE"
kill "$WP" 2>/dev/null
log "smoke done"
$PY "$R/$T/perf/bzg_stepprec/read_smoke.py" "$S" > "$S/REPORT.txt" 2>&1
cat "$S/REPORT.txt"
