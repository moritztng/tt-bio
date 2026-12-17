#!/bin/bash
# Functional smoke for the step-scoped token-DiT precision switch (`dit_sp<permille>`) on Galaxy .33.
# Four chips, each running its own pair of folds, so every comparison is WITHIN one chip: a digest that
# differs across cards would otherwise read as a lever effect (and a card-dependent output is a hard stop).
#
#   chip 6   n0    then sphi   -- the contamination gate. `sphi` is dit_sp750 with every step FORCED onto the
#                                 full-fidelity arm (TT_BIO_DIT_STEPPREC_ARM=hi). It must be BIT-EXACT with n0:
#                                 that is the direct evidence the low arm's extra warmups and second capture
#                                 left the full-fidelity program alone.
#   chip 7   lo    then splo   -- what the cheap arm actually computes, against the plain full-schedule lever
#                                 set. These are NOT expected to match: both captures share the step-invariant
#                                 conditioning, which the first (full-fidelity) warmups populate, so the forced
#                                 -lo fold reads full-fidelity conditioning where `lo` reads its own.
#   chip 13  sizes             -- dit_sp750 at 256 / 512 / 1024 tokens, the multi-size OOM smoke.
#   chip 15  sp750             -- the real unforced switch at 512, the fold the sweep will grade.
#
# No timing is claimed from any of this: four chips fold concurrently and the host is shared. Timing is the
# separate locked ABBA (`/tmp/bzg-timing.lock`).
set -u
R=/home/ttuser/bzg/bzg-dit-stepprec
PY=/home/ttuser/bzg/env/bin/python
DATA=/home/ttuser/bzg/bzg-main-grade/spd-data
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
. $R/tt-bio/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)          # count new claim lines from now, not from the start of the log
SEED=101
mkdir -p $R/smoke

log() { echo "$(date -u +%FT%TZ) $*"; }

# One bench run: <name> <chip> <inputs> <levers> [extra env ...]
run1() {
  local name=$1 c=$2 inputs=$3 lv=$4; shift 4
  local out=$R/smoke/$name
  [ -e $R/STOPPED-smoke ] && { log "$name: STOPPED"; return 3; }
  mkdir -p $out
  [ -d $R/mcache/c$c ] || { mkdir -p $R/mcache; cp -a $SEED_CACHE $R/mcache/c$c 2>/dev/null || mkdir -p $R/mcache/c$c; }
  local rc=1 try
  for try in 1 2 3; do
    ( cd $R/tt-bio && env TT_BIO_LEVERS="$lv" "$@" PYTHONPATH=$R/tt-bio TT_METAL_CACHE=$R/mcache/c$c \
        TT_VISIBLE_DEVICES=$c TT_BIO_LEASE_CARDS=$c TT_BIO_LEASE_HOLDER=worker:bzg-dit-stepprec \
        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
        timeout 5400 $PY perf/spd/bench.py --model boltz2 --data $DATA --out $out --chip $c \
        --arm "$name" --inputs "$inputs" --warm 1 --seed $SEED > $out/bench.log.$try 2>&1 )
    rc=$?
    [ $rc -eq 0 ] && { cp $out/bench.log.$try $out/bench.log; break; }
    # The chip's ethernet cores sometimes do not come back on open ("active ethernet core"); the board
    # needs a reset, not a different lever set. Same retry the ship-cell chain runs.
    [ -s $out/bench.jsonl ] && mv $out/bench.jsonl $out/bench.jsonl.try$try
    grep -q "active ethernet core" $out/bench.log.$try && flock /tmp/bzg-reset.lock \
      env PATH=/home/ttuser/bzg/env/bin:$PATH timeout 300 tt-smi -r $c >> $out/reset.log 2>&1
    cp $out/bench.log.$try $out/bench.log
    log "$name chip $c try $try rc=$rc, retrying"
  done
  echo "rc=$rc $(date -u +%FT%TZ)" > $out/status
  log "$name chip $c rc=$rc"
  return $rc
}

watch_pod() {   # stop everything within 60 s if anyone outside the campaign appears
  while [ ! -e $R/smoke/ALLDONE ]; do
    if f=$(foreign); then
      log "FOREIGN: $f -- stopping"; touch $R/STOPPED-smoke
      pkill -INT -f "bench.py --model boltz2 --data $DATA --out $R/smoke" || true
      sleep 20
      pkill -9 -f "bench.py --model boltz2 --data $DATA --out $R/smoke" || true
      return
    fi
    sleep 60
  done
}

log "smoke start, tt-bio $(md5sum $R/tt-bio/tt_bio/tenstorrent.py | cut -c1-8)"
watch_pod &
WP=$!

LV_N0="-diff_lanes"
LV_SP="-diff_lanes+dit_sp750"
LV_LO="-diff_lanes+dit_hifi2+dit_w8+dit_qkvf_h2"

( run1 n0    6  9TH6_512 "$LV_N0"; run1 sphi  6  9TH6_512 "$LV_SP" TT_BIO_DIT_STEPPREC_ARM=hi ) &
( run1 lo    7  9TH6_512 "$LV_LO"; run1 splo  7  9TH6_512 "$LV_SP" TT_BIO_DIT_STEPPREC_ARM=lo ) &
( run1 sizes 13 9TH6_256,9TH6_512,l1024 "$LV_SP" ) &
( run1 sp750 15 9TH6_512 "$LV_SP" ) &
wait

touch $R/smoke/ALLDONE
kill $WP 2>/dev/null
log "smoke done"
$PY $R/tt-bio/perf/bzg_stepprec/read_smoke.py $R/smoke > $R/smoke/REPORT.txt 2>&1
cat $R/smoke/REPORT.txt
