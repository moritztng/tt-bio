#!/bin/bash
# Seeds 105-108 for BOTH bzg-kl-joules grade sets, on chips 3, 4, 17, 25 (state/bzg/HOLDER).
# Why: at 4 seeds the cropped-512 set PASSED and the native 11-set FAILED on LRMSD alone, mean +2.75 A with a
# CI of [+0.39, +5.50] whose lower edge is 0.4 A against an A/A seed floor whose own mean |diff| is 4.98 A.
# That is the one marginal case where more seeds decide, so both sets double to 8 seeds (not just the failing
# one: extending only the set that went against the lever is the flattering direction). Pre-registered: the
# verdict is grade.py's verdict on the pooled 8-seed sets, whichever way each goes.
# Same tree, same arms, same data as run.sh; new output dirs so the 4-seed records stay untouched.
set -u
R=/home/ttuser/bzg/bzg-kl-joules
TREE=$R/tt-bio
RUN=${RUN:-$R/grade}
DATA=/home/ttuser/bzg/bzg-precision-graded/spd-data
G=/home/ttuser/bzg/census/guard.sh
export PATH=/home/ttuser/bzg/env/bin:$PATH
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TT_BIO_LEASE_HOLDER=worker:bzg-kl-joules PYTHONPATH=$TREE
mkdir -p "$RUN"
log() { echo "$(date -u +%FT%TZ) run8 $*" >> "$RUN/run.log"; }
g=$(bash "$G") || { log "NOT LAUNCHING: $g"; echo "$g" > "$RUN/STOPPED"; exit 3; }
cd "$TREE" || exit 1

job() {  # one process, one chip, chip lock held, pinned to the chip's two cores
  local chip=$1 to=$2 lg=$3; shift 3
  mkdir -p "$R/mcache/c$chip" "$R/tmp/c$chip"
  flock "/tmp/bzg-chip-$chip.lock" taskset -c "$chip,$((chip + 32))" \
    env TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip TT_METAL_CACHE=$R/mcache/c$chip TMPDIR=$R/tmp/c$chip \
    timeout "$to" python3 -u "$@" > "$lg" 2>&1 < /dev/null
}
reset_if_eth() { grep -q "active ethernet core" "$2" 2>/dev/null || return 0
  env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock timeout 300 tt-smi -r "$1" >> "$RUN/reset.log" 2>&1; }
bench() {  # bench CHIP SET ARMNAME ARMSPEC INPUTS
  local chip=$1 set=$2 name=$3 spec=$4 in=$5 out=$RUN/$2/$3/c$1s105
  mkdir -p "$out"; [ -s "$out/done" ] && return 0
  for try in 1 2 3; do
    bash "$G" > /dev/null || { log "STOP: guard"; touch "$RUN/STOPPED"; return 9; }
    job "$chip" 21600 "$out/bench.log.$try" perf/spd/bench.py --model boltz2 --data "$DATA" --out "$out" \
      --chip "$chip" --arm "$spec" --inputs "$in" --seed 105 --warm 3 && { date -u +%FT%TZ > "$out/done"; return 0; }
    log "retry $set/$name c$chip after $try"
    [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
    reset_if_eth "$chip" "$out/bench.log.$try"; sleep $((60 * try))
  done
  return 1
}
lane() { local name=$1; shift; log "start $name"; "$@"; log "end $name rc=$?"; }
GH2="gh2:L=+trimul_gin_hifi2"
# Per lane: cropped 512 set first (it holds the timed cell), then the native 11-set, n0 before gh2.
pair() { local chip=$1 ids=$2; local c512=""; for i in ${ids//,/ }; do c512="$c512,${i}_512"; done; c512=${c512#,}
  bench "$chip" g512 n0 n0 "$c512"; bench "$chip" g512 gh2 "$GH2" "$c512"
  bench "$chip" g11  n0 n0 "$ids";  bench "$chip" g11  gh2 "$GH2" "$ids"; }
lane c3  pair 3  9TH6,9W89,9W8A    &
lane c4  pair 4  9TY2,9W3L,9LV4    &
lane c17 pair 17 9LLG,28VJ,9HL2    &
lane c25 pair 25 9DBP,9PCQ         &
log "lanes $(jobs -p | tr '\n' ' ')"
wait
log "ALL RUN8 LANES FINISHED"
touch "$RUN/RUN8_DONE"
