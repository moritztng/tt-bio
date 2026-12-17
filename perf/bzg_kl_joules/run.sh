#!/bin/bash
# Detached bzg-kl-joules grade on .33 chips 4, 17, 25 (state/bzg/HOLDER). Guard before launch and every 5 min;
# on a foreign user every job is stopped within ~60 s and STOPPED is written.
# Arms: n0 = Boltz-2's served BH normal set, gh2 = the same set + `trimul_gin_hifi2` (T1's LayerNorm and input
# projection at HiFi2 over the trunk's HiFi3). The lever moves the digest, so it owes both grade sets: the
# cropped 512 set (where the fold's timed cell lives) and the 11-set at its native 515-791 tokens, seeds 101-104,
# 5 samples. T1 serves every one of those sizes, so neither set is bit-inert.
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
log() { echo "$(date -u +%FT%TZ) $*" >> "$RUN/run.log"; }
g=$(bash "$G") || { log "NOT LAUNCHING: $g"; echo "$g" > "$RUN/STOPPED"; exit 3; }
cd "$TREE" || exit 1

job() {  # job CHIP TIMEOUT OUTLOG cmd...: one process, one chip, chip lock held, pinned to the chip's two cores
  local chip=$1 to=$2 lg=$3; shift 3
  mkdir -p "$R/mcache/c$chip" "$R/tmp/c$chip"
  flock "/tmp/bzg-chip-$chip.lock" taskset -c "$chip,$((chip + 32))" \
    env TT_VISIBLE_DEVICES=$chip TT_BIO_LEASE_CARDS=$chip TT_METAL_CACHE=$R/mcache/c$chip TMPDIR=$R/tmp/c$chip \
    timeout "$to" python3 -u "$@" > "$lg" 2>&1 < /dev/null
}
reset_if_eth() {  # only our own chip, only on the known ethernet-core bring-up failure
  grep -q "active ethernet core" "$2" 2>/dev/null || return 0
  env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock timeout 300 tt-smi -r "$1" >> "$RUN/reset.log" 2>&1
}
bench() {  # bench CHIP SET ARMNAME ARMSPEC INPUTS
  local chip=$1 set=$2 name=$3 spec=$4 in=$5 out=$RUN/$2/$3/c$1
  mkdir -p "$out"; [ -s "$out/done" ] && return 0
  for try in 1 2 3; do
    job "$chip" 21600 "$out/bench.log.$try" perf/spd/bench.py --model boltz2 --data "$DATA" --out "$out" \
      --chip "$chip" --arm "$spec" --inputs "$in" --seed 101 --warm 3 && { date -u +%FT%TZ > "$out/done"; return 0; }
    log "retry $set/$name c$chip after $try"
    # a concurrent instance's retry archive can rotate a LIVE bench.jsonl (KLSDPA2 lesson): only this
    # lane ever writes here, and it is serialized by the chip lock.
    [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
    reset_if_eth "$chip" "$out/bench.log.$try"; sleep $((60 * try))
  done
  return 1
}
lane() { local name=$1; shift; log "start $name"; "$@"; log "end $name rc=$?"; }

A512="9TH6_512,9W89_512,9W8A_512,9TY2_512"
B512="9W3L_512,9LV4_512,9LLG_512,28VJ_512"
C512="9HL2_512,9DBP_512,9PCQ_512"
A11="9TH6,9W89,9W8A,9TY2"
B11="9W3L,9LV4,9LLG,28VJ"
C11="9HL2,9DBP,9PCQ"
GH2="gh2:L=+trimul_gin_hifi2"
# cropped set first on every lane: it is the set the timed cell lives in, so a stop mid-run still decides.
c4()  { bench 4  g512 n0 n0 "$A512"; bench 4  g512 gh2 "$GH2" "$A512"; bench 4  g11 n0 n0 "$A11"; bench 4  g11 gh2 "$GH2" "$A11"; }
c17() { bench 17 g512 n0 n0 "$B512"; bench 17 g512 gh2 "$GH2" "$B512"; bench 17 g11 n0 n0 "$B11"; bench 17 g11 gh2 "$GH2" "$B11"; }
c25() { bench 25 g512 n0 n0 "$C512"; bench 25 g512 gh2 "$GH2" "$C512"; bench 25 g11 n0 n0 "$C11"; bench 25 g11 gh2 "$GH2" "$C11"; }
PIDS=()
for l in c4 c17 c25; do setsid bash -c "$(declare -f log job reset_if_eth bench lane $l); \
  R=$R RUN=$RUN DATA=$DATA A512=$A512 B512=$B512 C512=$C512 A11=$A11 B11=$B11 C11=$C11 GH2=$GH2; lane $l $l" &
  PIDS+=($!); done
log "lanes ${PIDS[*]}"
echo "${PIDS[*]}" > "$RUN/lanes.pid"
while :; do
  alive=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ $alive = 1 ] || break
  for _ in $(seq 60); do sleep 5; done
  g=$(bash "$G") || {
    log "STOP foreign: $g"; echo "$(date -u +%FT%TZ) $g" > "$RUN/STOPPED"
    for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null; done; pkill -INT -f -- "--out $RUN/"; sleep 20
    for p in "${PIDS[@]}"; do kill -9 -- "-$p" 2>/dev/null; done; pkill -KILL -f -- "--out $RUN/"; exit 4; }
done
log "ALL LANES FINISHED"
date -u +%FT%TZ > "$RUN/ALL_DONE"
