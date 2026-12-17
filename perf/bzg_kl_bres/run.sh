#!/bin/bash
# Detached bzg-kl-bres campaign on .33 chips 4, 5, 13, 25 (state/bzg/HOLDER). Guard before launch and every 5 min;
# on a foreign user every job is stopped within ~60 s and STOPPED is written.
#   c4 : B=8 cfcb_512 ABBA (timing lock, 20 Hz power), then the multi-size probe (smoke + fp64 op error)
#   c5, c13, c25 : grade folds, arms n0 (main) and bres2 (+trimul_bres_hifi2), cropped 512 set,
#                  seeds 101-104 x 5 samples; c25 then repeats the size probe for cross-chip digests
set -u
R=/home/ttuser/bzg/bzg-kl-bres
TREE=$R/tt-bio
RUN=${RUN:-$R/out}
DATA=/home/ttuser/bzg/bzg-precision-graded/spd-data
G=/home/ttuser/bzg/census/guard.sh
export PATH=/home/ttuser/bzg/env/bin:$PATH
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TT_BIO_LEASE_HOLDER=worker:bzg-kl-bres PYTHONPATH=$TREE
mkdir -p "$RUN"
log() { echo "$(date -u +%FT%TZ) $*" >> "$RUN/run.log"; }
g=$(bash "$G") || { log "NOT LAUNCHING: $g"; echo "$g" > "$RUN/STOPPED"; exit 3; }
cd "$TREE" || exit 1

# job CHIP TIMEOUT OUTLOG cmd...: one process on one chip, chip lock held, pinned to the chip's two cores
job() {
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
bench() {  # bench CHIP ARMNAME ARMSPEC INPUTS
  local chip=$1 name=$2 spec=$3 in=$4 out=$RUN/grade/$2/c$1
  mkdir -p "$out"; [ -s "$out/done" ] && return 0
  for try in 1 2 3; do
    job "$chip" 14400 "$out/bench.log.$try" perf/spd/bench.py --model boltz2 --data "$DATA" --out "$out" \
      --chip "$chip" --arm "$spec" --inputs "$in" --seed 101 --warm 3 && { date -u +%FT%TZ > "$out/done"; return 0; }
    log "retry $name c$chip after $try"
    [ -s "$out/bench.jsonl" ] && mv "$out/bench.jsonl" "$out/bench.jsonl.try$try"
    reset_if_eth "$chip" "$out/bench.log.$try"; sleep $((60 * try))
  done
  return 1
}
probe() {  # probe CHIP
  [ -s "$RUN/sizes_c$1.done" ] && return 0
  job "$1" 7200 "$RUN/sizes_c$1.log" perf/bzg_kl_bres/probe_sizes.py --out "$RUN/sizes_c$1.json" \
    && date -u +%FT%TZ > "$RUN/sizes_c$1.done"
}
lane() {  # lane NAME steps...
  local name=$1; shift
  log "start $name"
  "$@"
  log "end $name rc=$?"
}
# The cropped 512 set only: every 11-set complex is 515-791 tokens, where bmm_res never serves Boltz-2 normal, so the
# lever is bit-inert there (probe_sizes.py checks off == on digests at 256/384/768/1024)
A="9TH6_512,9W89_512,9W8A_512,9TY2_512"
B="9W3L_512,9LV4_512,9LLG_512,28VJ_512"
C="9HL2_512,9DBP_512,9PCQ_512"
BRES="bres2:L=+trimul_bres_hifi2"
c4() {
  [ -s "$RUN/abba.done" ] || { job 4 10800 "$RUN/abba.log" perf/bzg_kl_bres/ab_b8_fold.py --out "$RUN/abba.json" \
    && date -u +%FT%TZ > "$RUN/abba.done"; }
  probe 4
}
c5() { bench 5 n0 n0 "$A"; bench 5 bres2 "$BRES" "$A"; }
c13() { bench 13 n0 n0 "$B"; bench 13 bres2 "$BRES" "$B"; }
c25() { bench 25 n0 n0 "$C"; bench 25 bres2 "$BRES" "$C"; probe 25; }
PIDS=()
for l in c4 c5 c13 c25; do setsid bash -c "$(declare -f log job reset_if_eth bench probe lane $l); \
  R=$R RUN=$RUN DATA=$DATA A=$A B=$B C=$C BRES=$BRES; lane $l $l" & PIDS+=($!); done
log "lanes ${PIDS[*]}"
echo "${PIDS[*]}" > "$RUN/lanes.pid"
while :; do
  alive=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ $alive = 1 ] || break
  for _ in $(seq 60); do sleep 5; done
  g=$(bash "$G") || {
    log "STOP foreign: $g"; echo "$(date -u +%FT%TZ) $g" > "$RUN/STOPPED"
    # timeout(1) puts each job in its own process group, so the jobs are stopped by their --out path too
    for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null; done; pkill -INT -f -- "--out $RUN/"; sleep 20
    for p in "${PIDS[@]}"; do kill -9 -- "-$p" 2>/dev/null; done; pkill -KILL -f -- "--out $RUN/"; exit 4; }
done
log "ALL LANES FINISHED"
date -u +%FT%TZ > "$RUN/ALL_DONE"
