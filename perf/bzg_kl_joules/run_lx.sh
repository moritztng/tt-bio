#!/bin/bash
# The `trimul_gin_hifi2_lx` arm of both bzg-kl-joules grade sets, seeds 101-108, on the chips that are free.
# Only the new arm runs: the n0 baseline folds for the same complexes and the same seeds already exist under
# $BASE/grade/<set>/n0/ from run.sh and run8.sh, and grade.py pairs by complex and seed, not by directory.
# That is sound because the base arm is BIT-IDENTICAL across the two trees: chips 10 and 14 at bd854c045
# (the lx commit) fold the B=8 cell to digest 424c17339d30b291, the same digest chip 3 read at ea94f2b17.
# The unscoped lever FAILed the 8-seed grade on ipTM (-0.0251); this arm keeps the final recycling cycle,
# which is the one the confidence head reads, at the trunk's own fidelity.
set -u
LX=/home/ttuser/bzg/bzg-kl-joules-lx          # the lx tree (bd854c045)
BASE=/home/ttuser/bzg/bzg-kl-joules           # the n0 baseline folds and the scored grades
TREE=$LX/tt-bio
RUN=${RUN:-$LX/grade}
DATA=/home/ttuser/bzg/bzg-precision-graded/spd-data
G=/home/ttuser/bzg/census/guard.sh
export PATH=/home/ttuser/bzg/env/bin:$PATH
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TT_BIO_LEASE_HOLDER=worker:bzg-kl-joules PYTHONPATH=$TREE
mkdir -p "$RUN"
log() { echo "$(date -u +%FT%TZ) run_lx $*" >> "$RUN/run.log"; }
g=$(bash "$G") || { log "NOT LAUNCHING: $g"; echo "$g" > "$RUN/STOPPED"; exit 3; }
cd "$TREE" || exit 1

job() {  # one process, one chip, chip lock held, pinned to the chip's two cores
  local chip=$1 to=$2 lg=$3; shift 3
  mkdir -p "$LX/mcache/c$chip" "$LX/tmp/c$chip"
  flock "/tmp/bzg-chip-$chip.lock" taskset -c "$chip,$((chip + 32))" \
    env TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip TT_METAL_CACHE=$LX/mcache/c$chip TMPDIR=$LX/tmp/c$chip \
    timeout "$to" python3 -u "$@" > "$lg" 2>&1 < /dev/null
}
reset_if_eth() { grep -q "active ethernet core" "$2" 2>/dev/null || return 0
  env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock timeout 300 tt-smi -r "$1" >> "$RUN/reset.log" 2>&1; }
bench() {  # bench CHIP SET SEED INPUTS
  local chip=$1 set=$2 seed=$3 in=$4 out=$RUN/$2/lx/c$1s$3
  mkdir -p "$out"; [ -s "$out/done" ] && return 0
  for try in 1 2 3; do
    bash "$G" > /dev/null || { log "STOP: guard"; touch "$RUN/STOPPED"; return 9; }
    job "$chip" 21600 "$out/bench.log.$try" perf/spd/bench.py --model boltz2 --data "$DATA" --out "$out" \
      --chip "$chip" --arm "lx:L=+trimul_gin_hifi2_lx" --inputs "$in" --seed "$seed" --warm 3 \
      && { date -u +%FT%TZ > "$out/done"; return 0; }
    log "retry $set/s$seed c$chip after $try"
    [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
    reset_if_eth "$chip" "$out/bench.log.$try"; sleep $((60 * try))
  done
  return 1
}
lane() { local name=$1; shift; log "start $name"; "$@"; log "end $name rc=$?"; }
# Per lane: the cropped 512 set first (it holds the timed cell), seeds 101-104 before 105-108, so a stop
# half way still leaves a scoreable 4-seed grade of both sets.
pair() { local chip=$1 ids=$2; local c512=""; for i in ${ids//,/ }; do c512="$c512,${i}_512"; done; c512=${c512#,}
  bench "$chip" g512 101 "$c512"; bench "$chip" g11 101 "$ids"
  bench "$chip" g512 105 "$c512"; bench "$chip" g11 105 "$ids"; }
lane c15 pair 15 9TH6,9W89,9W8A &
lane c4  pair 4  9TY2,9W3L,9LV4 &
lane c17 pair 17 9LLG,28VJ,9HL2 &
lane c25 pair 25 9DBP,9PCQ      &
log "lanes $(jobs -p | tr '\n' ' ')"
wait
log "ALL RUN_LX LANES FINISHED"
touch "$RUN/RUNLX_DONE"
