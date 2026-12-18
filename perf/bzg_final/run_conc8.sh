#!/bin/bash
# Standalone 8-chip concurrent width-16 160 W server cell on exact origin/main (b184bebc4f).
# Waits for bzg-final Phase 1 bit-exactness (digest/summary.txt = PASS, zero cc1plus compiles),
# seeds metal-cache from Phase 1 c30-final, verifies 160 W pre/post on all 8 chips, and runs
# a 300 s concurrent steady cell with foreign-user guard every 60 s.
set -u

R=/home/ttuser/bzg/bzg-final
export PATH=/home/ttuser/bzg/env/bin:$PATH
TREE="${TREE:-$R/tree-main86}"
OUTDIR="${OUTDIR:-$R/conc8-w16}"
SEED_CACHE_PRIMARY="$R/mcache/c30-final"
SEED_CACHE_FALLBACK=/home/ttuser/bzg/census/metal-cache
TDP=/home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp
G=/home/ttuser/bzg/census/guard.sh
PY=/home/ttuser/bzg/env/bin/python
CHIPS="${CHIPS:-0 1 2 3 4 6 10 11}"
DUR="${DUR:-300}"
WAIT_P1="${WAIT_P1:-1}"
STOP="$OUTDIR/STOPPED"
DONE="$R/conc8.done"

log() { echo "$(date -u +%FT%TZ) $*"; }
stopped() { [ -e "$STOP" ] && echo yes; }

chip_to_node() {
  local c=$1
  if [ "$c" -le 15 ]; then echo "$c"
  elif [ "$c" -le 23 ]; then echo $((c + 8))
  else echo $((c - 8))
  fi
}

check_guard() {
  local g
  g=$(bash "$G") || { echo "$g"; return 1; }
  return 0
}

set_and_check_160w() {
  local chip=$1 node out telem try
  node=$(chip_to_node "$chip") || return 1
  for try in 1 2 3; do
    out=$(flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$node" set 160 2>&1 | tail -1) || true
    telem=$(flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$node" telem 2>&1 | tail -1) || true
    if echo "$telem" | grep -q "tdp_limit 160 "; then
      echo "$telem"
      return 0
    fi
    sleep 2
  done
  log "ERROR: chip $chip (node $node) tdp_limit not 160 W: $telem"
  return 1
}

read_telem() {
  local chip=$1 node
  node=$(chip_to_node "$chip")
  flock -w 300 /tmp/bzg-reset.lock timeout 30 "$TDP" "$node" telem 2>&1 | tail -1 || true
}

guard_loop() {
  while sleep 60; do
    [ -e "$DONE" ] && return 0
    local why
    if ! why=$(check_guard); then
      log "STOP (FOREIGN): $why"
      echo "$(date -u +%FT%TZ) $why" > "$STOP"
      pkill -INT -f "conc8_w16_c" 2>/dev/null || true
      sleep 20
      pkill -KILL -f "conc8_w16_c" 2>/dev/null || true
      return 1
    fi
  done
}

mkdir -p "$OUTDIR" "$R/out"
rm -f "$STOP" "$DONE"

if ! why=$(check_guard); then
  log "REFUSED: $why"
  exit 3
fi

SHA=$(git -C "$TREE" rev-parse --short=10 HEAD 2>/dev/null || cat "$TREE/.commit" 2>/dev/null || echo unknown)
log "conc8 start chips=($CHIPS) dur=${DUR}s tree=$TREE sha=$SHA wait_p1=$WAIT_P1"

guard_loop &
GPID=$!
trap 'kill "$GPID" 2>/dev/null || true' EXIT

if [ "$WAIT_P1" = "1" ]; then
  log "waiting for Phase 1 digest/summary.txt (zero cc1plus noise)..."
  while [ ! -s "$R/digest/summary.txt" ]; do
    [ -n "$(stopped)" ] && { log "STOPPED while waiting for Phase 1"; exit 3; }
    if [ -e "$R/STOPPED" ]; then
      log "Phase 1 supervisor STOPPED — aborting conc8"
      exit 3
    fi
    sleep 15
  done
  if ! grep -q "^DIGEST_VERDICT: PASS" "$R/digest/summary.txt"; then
    log "Phase 1 digest verdict did not PASS — aborting conc8"
    tail -n 10 "$R/digest/summary.txt"
    exit 5
  fi
  # Wait up to 60 s for any trailing cc1plus from Phase 1 to exit
  for _ in $(seq 12); do
    pgrep -f "cc1plus.*bzg-final" >/dev/null 2>&1 || break
    sleep 5
  done
  log "Phase 1 PASS confirmed and cc1plus drained; launching 8-chip concurrent cell"
fi

for c in $CHIPS; do
  t=$(set_and_check_160w "$c") || exit 4
  log "pre-160w c$c: $t"
done

SEED="$SEED_CACHE_PRIMARY"
[ -d "$SEED" ] || SEED="$SEED_CACHE_FALLBACK"

run_one() {
  local c=$1 name="conc8_w16_c${1}" d="$OUTDIR/c${1}-final" rc=1 try nr=1 t0 t1
  mkdir -p "$d/out"
  [ -d "$d/metal-cache" ] || cp -a "$SEED" "$d/metal-cache" 2>/dev/null || mkdir -p "$d/metal-cache"
  for try in 1 2; do
    [ -n "$(stopped)" ] && return 3
    if [ "$nr" = "0" ]; then
      env -u TT_VISIBLE_DEVICES flock -w 300 /tmp/bzg-reset.lock tt-smi -r "$c" >> "$d/out/${name}.reset.log" 2>&1 || true
      sleep 2
    fi
    t0=$(set_and_check_160w "$c") || return 4
    echo "pre:  $(date -u +%FT%TZ) $t0" > "$d/out/${name}.tdp"
    env PYTHONPATH="$TREE" NO_RESET=1 BZG_DIR="$d" DURATION_S="$DUR" TIMING_LOCK_MODE=sh \
      timeout 2700 bash "$TREE/perf/bzg_cell1/run.sh" "$name" "$c" --width 16 >> "$R/out/conc8_run.log" 2>&1
    rc=$?
    t1=$(read_telem "$c")
    echo "post: $(date -u +%FT%TZ) $t1" >> "$d/out/${name}.tdp"
    [ $rc -eq 0 ] && break
    grep -q "active ethernet core" "$d/out/${name}.log" 2>/dev/null || break
    log "conc8 c$c try $try rc=$rc (eth core), retrying with reset"
    rm -f "$d/out/${name}.json"
    nr=0
  done
  log "conc8 c$c rc=$rc ($t1)"
  return $rc
}

PIDS=()
for c in $CHIPS; do
  run_one "$c" > "$R/out/conc8_c${c}.log" 2>&1 &
  PIDS+=($!)
  sleep 1
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

[ -n "$(stopped)" ] && { log "STOPPED during conc8"; exit 3; }

"$PY" "$R/tree-final/perf/bzg_final/read_final.py" conc "$OUTDIR" "$R/abba-w16" > "$OUTDIR/summary.txt" 2>&1
RC=$?
cat "$OUTDIR/summary.txt"
date -u +%FT%TZ > "$DONE"
log "CONC8 DONE rc=$RC"
exit $RC
